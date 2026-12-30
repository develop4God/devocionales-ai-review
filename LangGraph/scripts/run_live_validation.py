"""
Drive the real graph live, over every (entry_id, field) in a corpus file, with no
pre-collected findings -- flag_pass calls a real model per item (unlike
run_review_batch_pipeline.py, which replays Fireworks-batch-collected findings via
a monkeypatched run_flag_pass). Built for validating a freshly generated file (e.g.
a new devotional year) against a live sync provider (Groq) before any batch step
exists for it.

Same ledger/checkpoint/thread-per-item pattern as run_review_batch_pipeline.py: one
thread_id per item so a crash never touches earlier items' checkpointed state, a
JSONL ledger flushed after every item as the real "what's done" record, and a
resumable re-run driven by load_ledger_done_keys.

human_confirm is not bypassed -- it still runs as a real interrupt(); this driver
auto-resolves it, but NOT the same way run_review_batch_pipeline.py's
--interactive=False path does. See auto_decide()'s own docstring: only "typo"
findings the critic marked is_valid are auto-applied -- grammar and
awkward_phrasing findings are always recorded in the ledger for a human review
pass, never auto-applied, after a real audit found critic_pass's own proposed
replacement can itself be wrong or drop unrelated content, undetected by every
other stage in the pipeline.

On a 429 rate-limit error, sleeps for the duration Groq's own error message
reports ("Please try again in Xs") plus a safety margin, then retries the same
item in place -- Groq's TPM cap (8000/min on the free tier, confirmed against
this run on 2026-08-27) means a burst of ~4-6 items reliably triggers one, so
without this the run would need ~150+ manual re-invocations to cover a 732-item
file. A quota-exhaustion error (not a per-minute rate limit -- e.g. a daily cap)
still stops the run cleanly, since sleeping through that could mean waiting until
the next day.

Parallel workers: run this script once per worker, each with its own --provider
(a provider id from config/providers.yml -- e.g. 'groq_gpt_oss_120b' or
'ollama_local'), its own --checkpoint (SqliteSaver is not safe for concurrent
writers), a distinct --shard i/N, and -- this is the part that must not be skipped
-- the SAME --ledger path across every worker of one run. To add a worker to an
already-running review later, just run the command again with a new --provider and
an updated --shard -- no config file needs to be authored. (--config still exists
for overriding process-wide settings like max_retries/retry_delay_s via an
alternate providers.yml, but --provider is the normal way to pick which model a
worker uses.)

--shard partitions the full item list itself (all_items), not each worker's own
pending list, and every worker computes pending against that one shared ledger
before sharding. That is what keeps two workers from ever validating the same
(entry_id, field): the ledger is the single shared "what's done" record, read
fresh at each worker's startup, so a worker that starts after another has
already finished part of its own shard correctly skips those items too.
Concurrent appends to one ledger file are safe here (each row is written with
one buffered write() call of a pre-formatted line, and the file is only ever
read once, at startup, not polled) -- but NEVER point two workers at different
--ledger paths for the same run; each would then only see its own progress and
recompute the shard against a stale/incomplete view of the full item list.

--role is required, with no default: an earlier run silently used roles.yml's
default_role ("native_reader", typo/grammar/awkward_phrasing) when
"native_reader_batch" (typo/grammar only) was the actually-intended scope --
awkward_phrasing is the noisiest, highest-false-positive category, and the
unnoticed default silently broadened what got flagged. Pass the role you
actually want, every run.

Usage (two-worker example -- note the shared --ledger, separate --checkpoint):
    uv run python scripts/run_live_validation.py \
        --corpus-file /path/to/Devocional_year_2027_es.json \
        --language Spanish --language-key es --fields reflexion,oracion \
        --checkpoint data/checkpoints/run_worker1.sqlite \
        --ledger data/checkpoints/run_ledger.jsonl \
        --provider groq_gpt_oss_120b \
        --role native_reader_batch \
        --shard 1/2 &

    uv run python scripts/run_live_validation.py \
        --corpus-file /path/to/Devocional_year_2027_es.json \
        --language Spanish --language-key es --fields reflexion,oracion \
        --checkpoint data/checkpoints/run_worker2.sqlite \
        --ledger data/checkpoints/run_ledger.jsonl \
        --provider ollama_local \
        --role native_reader_batch \
        --shard 2/2 &
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import openai
from langgraph.types import Command

_RETRY_AFTER_RE = re.compile(r"try again in ([\d.]+)s", re.IGNORECASE)
_LIMIT_DETAIL_RE = re.compile(
    r"\((?:TPM|OTPM|RPM)\): Limit \d+(?:, Used \d+)?, Requested \d+"
)
# Consecutive "request too large" 429s before an item is skipped. Groq's rejection is
# intermittent for the same request (measured 2026-12-10: 272 items cleared after a
# median 9 / p90 33 / max 147 consecutive retries), so only a streak well past that
# range is treated as a genuinely stuck item. The streak resets on any other outcome.
_MAX_TOO_LARGE_STREAK = 300
_RETRY_AFTER_SAFETY_MARGIN_S = 2.0
_DEFAULT_RETRY_AFTER_S = 10.0


def iter_entry_fields(document: dict, language_key: str, fields: list[str]):
    """Yields (entry_id, field, field_path, text) for every entry/field where the
    field is present and non-empty, in corpus (date, index) order."""
    lang_data = document.get("data", {}).get(language_key, {})
    for date in sorted(lang_data):
        for i, entry in enumerate(lang_data[date]):
            entry_id = entry.get("id")
            if not entry_id:
                continue
            for field in fields:
                text = entry.get(field, "")
                if not text:
                    continue
                field_path = f"data.{language_key}.{date}.{i}.{field}"
                yield entry_id, field, field_path, text


def load_ledger_done_keys(ledger_path: str) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    p = Path(ledger_path)
    if not p.exists():
        return done
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done.add((row["entry_id"], row["field"]))
    return done


_AUTO_APPLY_CATEGORIES = {"typo"}


def auto_decide(critic_findings: list[dict]) -> list[int]:
    """
    Only "typo" findings the critic marked is_valid are eligible for unattended
    apply. grammar and awkward_phrasing are never auto-applied here, regardless of
    critic verdict -- a real audit of 191 items validated on 2026-08-27 found
    critic_pass's own proposed replacement_text can itself be wrong (a real word
    "corrected" to a non-word, or a meaning-changing substitution presented as a
    typo fix) or can silently drop content unrelated to the claimed issue,
    undetected by verify_pass, critic_pass, or drift_check_pass. typo had the
    lowest observed drift rate of the three categories in that same audit (9% vs
    28% for awkward_phrasing), and is the category this project's own
    domain/language_check.py (LanguageTool) and domain/dictionary.py (KWF) already
    exist specifically to ground in a real dictionary/rule source rather than a
    model's unaided judgment -- but even typo findings are not risk-free (2 wrong-
    word substitutions were found in that audit), so this is "lowest-risk category
    eligible for unattended handling," not "guaranteed correct." grammar and
    awkward_phrasing findings still appear in critic_findings for the ledger record
    and a later human review pass -- they are simply excluded from applied_indices
    and therefore never reach fix_pass here.
    """
    return [
        i
        for i, cf in enumerate(critic_findings)
        if cf["is_valid"] and cf["category"] in _AUTO_APPLY_CATEGORIES
    ]


def run_one(
    graph,
    entry_id: str,
    field: str,
    file_path: str,
    file_text: str,
    field_path: str,
    language: str,
    provider_id: str | None,
    role_id: str,
) -> dict:
    thread_id = f"{entry_id}:{field}"
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke(
        {
            "file_path": file_path,
            "file_text": file_text,
            "field_path": field_path,
            "language": language,
            "entry_id": entry_id,
            "provider_id": provider_id,
            "role_id": role_id,
        },
        config=config,
    )

    if "__interrupt__" not in result:
        raise RuntimeError(
            f"{thread_id}: graph did not pause at human_confirm as expected"
        )

    critic_findings = result["__interrupt__"][0].value["critic_findings"]
    apply_indices = auto_decide(critic_findings)

    final = graph.invoke(Command(resume={"apply": apply_indices}), config=config)

    status = "validated_not_applied"
    if "__interrupt__" in final:
        final = graph.invoke(Command(resume={"apply": []}), config=config)
        status = "drift_needs_review"

    return {
        "entry_id": entry_id,
        "field": field,
        "thread_id": thread_id,
        "provider_id": provider_id,
        "role_id": role_id,
        "review_note": final.get("review_note"),
        "raw_findings_count": len(result.get("raw_findings", [])),
        "verified_count": len(final.get("verified_findings", [])),
        "discarded_count": len(final.get("discarded_findings", [])),
        "critic_findings": [
            {
                "quoted_text": cf["quoted_text"],
                "category": cf["category"],
                "is_valid": cf["is_valid"],
                "replacement_text": cf.get("replacement_text"),
                "critic_reasoning": cf["critic_reasoning"],
                "needs_human_review": cf.get("needs_human_review", False),
            }
            for cf in critic_findings
        ],
        # Rejections used to be counted nowhere; recorded so a real finding lost to a
        # bad quote can be audited later instead of vanishing.
        "rejected_findings": [
            {
                "quoted_text": rf["quoted_text"],
                "issue": rf["issue"],
                "proposed_text": rf.get("proposed_text"),
                "reason": "quoted_text not found in entry text",
            }
            for rf in final.get("rejected_findings", [])
        ],
        "snapped_findings": [
            {"quoted_text": vf["quoted_text"], "snapped_from": vf["snapped_from"]}
            for vf in final.get("verified_findings", [])
            if vf.get("snapped_from")
        ],
        "applied_indices": apply_indices,
        "fix_summary": final.get("fix_summary"),
        "drift_detected": final.get("drift_detected"),
        "drift_notes": final.get("drift_notes"),
        "validation_passed": final.get("validation_passed"),
        "validation_error": final.get("validation_error"),
        "status": status,
    }


def _failing_node(e: Exception) -> str:
    """Name of the innermost domain module in the traceback (flag/critic/drift/...),
    so a 429 in the logs says which pipeline call hit it."""
    node = "?"
    tb = e.__traceback__
    while tb is not None:
        path = tb.tb_frame.f_code.co_filename
        if "content_batch_graph/domain/" in path or "content_batch_graph/graph" in path:
            node = Path(path).stem + "." + tb.tb_frame.f_code.co_name
        tb = tb.tb_next
    return node


def classify_rate_limit_error(e: Exception) -> str | None:
    """
    Returns "per_minute" (safe to sleep-and-retry), "daily_quota" (stop the run --
    sleeping through this could mean waiting until the next day),
    "request_too_large" (the request alone exceeds the enforced cap; retried a bounded
    number of times, then the item is skipped), or None (not a rate-limit/quota error at all).

    Distinguished by the error message's own wording: Groq's per-minute cap says
    "tokens per minute (TPM)" and includes a retry-after duration (confirmed
    against a real 429 on 2026-08-27); a daily cap says "tokens per day (TPD)" per
    this project's own prior history hitting it (see config/providers.yml's
    default_provider notes).
    """
    if isinstance(e, openai.RateLimitError):
        message = str(e)
    elif isinstance(e, openai.BadRequestError):
        code = e.body.get("code") if isinstance(e.body, dict) else None
        if code not in {"rate_limit_exceeded", "quota_exceeded"}:
            return None
        message = e.body.get("message", "") if isinstance(e.body, dict) else ""
    else:
        return None

    lowered = message.lower()
    if "request too large" in lowered or "exceed the enforced limit" in lowered:
        # Real Groq 429 (2026-12-10): "Request too large ... on output tokens per
        # minute (OTPM): Limit 1000, Requested 1034 ... exceed the enforced limit".
        # A retry can still succeed (the expected output size varies per call), so the
        # caller retries up to _MAX_TOO_LARGE_STREAK times before skipping the item.
        return "request_too_large"
    if "per day" in lowered or "tpd" in lowered:
        return "daily_quota"
    return "per_minute"


def parse_retry_after_seconds(e: Exception) -> float:
    message = str(e)
    if isinstance(e, openai.BadRequestError) and isinstance(e.body, dict):
        message = e.body.get("message", message)
    match = _RETRY_AFTER_RE.search(message)
    if match:
        return float(match.group(1)) + _RETRY_AFTER_SAFETY_MARGIN_S
    return _DEFAULT_RETRY_AFTER_S


def apply_shard(items: list, shard: str | None) -> list:
    """
    Filters items down to those whose position is congruent to i-1 mod N, for
    shard "i/N" (1-indexed). Returns items unchanged if shard is None/empty.

    Must be applied to the full, stable item list (main()'s all_items, in fixed
    corpus order) -- NOT to a "pending" list already filtered by what's done in
    a ledger. Sharding a filtered list makes a shard's membership shift as items
    get done (by this worker or any other sharing the same --ledger), which is
    exactly how two workers can end up both claiming the same item. Sharded
    first, filtered by the ledger second, is the only order that keeps shard
    membership fixed for the run's whole lifetime.
    """
    if not shard:
        return items
    shard_i, shard_n = (int(x) for x in shard.split("/"))
    if not (1 <= shard_i <= shard_n):
        raise ValueError(f"--shard i/N requires 1 <= i <= N, got {shard!r}")
    return [item for idx, item in enumerate(items) if idx % shard_n == shard_i - 1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-file", required=True)
    parser.add_argument("--language", required=True, help='e.g. "Spanish"')
    parser.add_argument("--language-key", default="es")
    parser.add_argument("--fields", default="reflexion,oracion")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a providers.yml to use instead of config/providers.yml -- "
        "lets a parallel worker run its own provider (e.g. one config with "
        "default_provider: ollama_local, another with a Groq fallback key) "
        "without touching the shared config file.",
    )
    parser.add_argument(
        "--shard",
        default=None,
        help='"i/N" (1-indexed, e.g. "1/3") -- process only the items whose '
        "position in the full corpus item list (not the pending list) is "
        "congruent to i-1 mod N. Partitioned against the full list, not pending, "
        "so a shard's membership never shifts as items get done -- required for "
        "correctness when multiple workers share one --ledger (see module "
        "docstring). Omit to process everything pending.",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="A provider id from config/providers.yml (or whichever file --config "
        "points at) to use for every model call this worker makes -- e.g. "
        "'cerebras_default' or 'groq_gpt_oss_120b'. Lets a new worker join a run on "
        "a specific provider without hand-authoring a separate providers.yml with a "
        "different default_provider. Omit to use the configured default_provider.",
    )
    parser.add_argument(
        "--role",
        required=True,
        help="A role id from config/roles.yml -- e.g. 'native_reader_batch' for "
        "typo/grammar only, or 'native_reader' for typo/grammar/awkward_phrasing. "
        "REQUIRED, no default: a prior run silently used roles.yml's default_role "
        "('native_reader', which also flags awkward_phrasing -- the noisiest, "
        "highest-false-positive category) when 'native_reader_batch' (typo/grammar "
        "only) was the actually-intended scope for this pass. Pass the role you "
        "actually want every time, rather than relying on whatever roles.yml's "
        "default happens to be.",
    )
    args = parser.parse_args()

    if args.config:
        os.environ["CONTENT_BATCH_GRAPH_PROVIDERS_CONFIG"] = args.config

    from content_batch_graph.domain.providers import (
        get_model,
        resolve_default_provider_id,
    )
    from content_batch_graph.domain.roles import get_role
    from content_batch_graph.domain.structured_call import UnusableResponseError
    from content_batch_graph.graph import compile_graph

    provider_id = args.provider
    if provider_id:
        # Fails fast, before any corpus/graph work, if --provider names an id that
        # doesn't exist or isn't enabled in the config in effect -- same validation
        # get_model() already does, just surfaced at startup instead of on the
        # first item.
        get_model(provider_id)
    else:
        provider_id = resolve_default_provider_id()
    print(f"this worker's provider: {provider_id}")

    role_id = args.role
    get_role(role_id)  # fails fast if --role names an unknown role id
    print(f"this worker's role: {role_id}")

    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)

    fields = [f.strip() for f in args.fields.split(",") if f.strip()]

    with open(args.corpus_file, encoding="utf-8") as f:
        document = json.load(f)

    all_items = list(iter_entry_fields(document, args.language_key, fields))
    shard_items = apply_shard(all_items, args.shard)
    done = load_ledger_done_keys(args.ledger)
    pending = [item for item in shard_items if (item[0], item[1]) not in done]

    print(f"total (entry_id, field) items in corpus: {len(all_items)}")
    if args.shard:
        print(f"this worker's shard ({args.shard}): {len(shard_items)} items")
    print(f"already in ledger (any worker): {len(done)}")
    print(f"pending this run: {len(pending)}")

    if not pending:
        print("nothing to do.")
        return 0

    graph, conn_cm = compile_graph(args.checkpoint)

    processed = 0
    skipped_too_large: list[str] = []
    unanswered: list[str] = []
    try:
        with open(args.ledger, "a", encoding="utf-8") as ledger_f:
            for entry_id, field, field_path, text in pending:
                row = None
                too_large_streak = 0
                while True:
                    try:
                        row = run_one(
                            graph,
                            entry_id,
                            field,
                            args.corpus_file,
                            text,
                            field_path,
                            args.language,
                            provider_id,
                            role_id,
                        )
                        break
                    except UnusableResponseError as e:
                        # No ledger row: the item stays pending for a later run.
                        unanswered.append(f"{entry_id}:{field}")
                        print(
                            f"  NO USABLE RESPONSE {entry_id}:{field}: {e}",
                            file=sys.stderr,
                        )
                        break
                    except (openai.RateLimitError, openai.BadRequestError) as e:
                        rate_limit_kind = classify_rate_limit_error(e)
                        if rate_limit_kind is None:
                            raise
                        if rate_limit_kind == "daily_quota":
                            print(
                                f"\nSTOPPED on daily quota after {processed}/{len(pending)} "
                                f"items this run: {e}",
                                file=sys.stderr,
                            )
                            conn_cm.__exit__(None, None, None)
                            return 1
                        node = _failing_node(e)
                        detail = _LIMIT_DETAIL_RE.search(str(e))
                        detail = detail.group(0) if detail else str(e)[:160]
                        if rate_limit_kind == "request_too_large":
                            too_large_streak += 1
                            if too_large_streak >= _MAX_TOO_LARGE_STREAK:
                                # No ledger row: the item stays pending so a later run
                                # (different provider/max_tokens) picks it up again.
                                skipped_too_large.append(f"{entry_id}:{field}")
                                print(
                                    f"  SKIPPED {entry_id}:{field} [{node}] after "
                                    f"{too_large_streak} consecutive too-large 429s: {detail}",
                                    file=sys.stderr,
                                )
                                break
                        else:
                            too_large_streak = 0
                        wait_s = parse_retry_after_seconds(e)
                        print(
                            f"  429 {rate_limit_kind} on {entry_id}:{field} [{node}] "
                            f"{detail}; sleeping {wait_s:.1f}s...",
                            file=sys.stderr,
                        )
                        time.sleep(wait_s)

                if row is None:  # skipped: too large, or no usable response
                    continue
                ledger_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                ledger_f.flush()
                processed += 1
                print(
                    f"[{processed}/{len(pending)}] {entry_id}:{field} -> "
                    f"{len(row['applied_indices'])}/{len(row['critic_findings'])} applied, "
                    f"validation_passed={row['validation_passed']}"
                )
    except Exception as e:  # noqa: BLE001 -- deliberate: any unhandled error stops
        # the run cleanly (ledger flushed, checkpoint closed) rather than crashing
        # mid-write; run_review_batch_pipeline.py uses the same top-level catch-all
        # for the same reason. Rate-limit/quota errors are already handled above
        # and never reach here.
        traceback.print_exc()
        print(
            f"\nSTOPPED on error after {processed}/{len(pending)} items this run: {e}",
            file=sys.stderr,
        )
        conn_cm.__exit__(None, None, None)
        return 1

    conn_cm.__exit__(None, None, None)
    if skipped_too_large:
        print(
            f"\nWARNING: {len(skipped_too_large)} items skipped (request too large), "
            f"NOT in ledger: {', '.join(skipped_too_large)}",
            file=sys.stderr,
        )
    if unanswered:
        print(
            f"\nWARNING: {len(unanswered)} items got no usable response, "
            f"NOT in ledger: {', '.join(unanswered)}",
            file=sys.stderr,
        )
    print(
        f"\ndone. {processed} items processed this run, "
        f"{len(done) + processed}/{len(all_items)} total in ledger."
    )
    # Nonzero so launchers do not read an incomplete shard as a finished one.
    return 1 if skipped_too_large or unanswered else 0


if __name__ == "__main__":
    raise SystemExit(main())
