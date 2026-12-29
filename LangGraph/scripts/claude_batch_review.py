"""
Review a corpus file with Claude through the Message Batches API.

Dry run by default: prints the request count and a cost estimate, sends nothing.
--submit sends the batch and prints its id; --collect <id> writes the results.
--results-file <path> does the same from a results file downloaded from the Console.
Pass the same corpus, fields and --only file to either as to --submit, with the
corpus unchanged since. --ledger also writes a findings-review ledger.
The API key is read from the environment (ANTHROPIC_API_KEY or an `ant` profile).

    python scripts/claude_batch_review.py --corpus-file c.json --language Filipino \
        --language-key fil --role native_reader_batch_fil --out data/reviews/x.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_live_validation import iter_entry_fields

from content_batch_graph.domain.claude_batch import (
    build_requests,
    estimate_cost,
    ledger_rows,
    parse_results,
    select_items,
)
from content_batch_graph.domain.roles import get_role


def read_keys(path: str | None) -> list[tuple[str, str]] | None:
    """(entry_id, field) pairs from a file with one "entry_id field" per line."""
    if path is None:
        return None
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    keys = []
    for line in lines:
        if line.strip():
            entry_id, field = line.split()
            keys.append((entry_id, field))
    return keys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-file", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--language-key", required=True)
    parser.add_argument("--fields", default="reflexion,oracion")
    parser.add_argument("--role", required=True)
    parser.add_argument("--model", default="claude-sonnet-5-6")
    parser.add_argument("--only", help='file of "entry_id field" lines to review')
    parser.add_argument("--out", required=True, help="results JSONL")
    parser.add_argument("--ledger", help="new findings-review ledger JSONL")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--submit", action="store_true")
    action.add_argument("--collect", metavar="BATCH_ID")
    action.add_argument("--results-file", help="results downloaded from the Console")
    args = parser.parse_args()
    if args.ledger and not (args.collect or args.results_file):
        parser.error("--ledger needs --collect or --results-file")
    if args.ledger and Path(args.ledger).exists():
        parser.error(f"{args.ledger} exists; it may hold dispositions")

    document = json.loads(Path(args.corpus_file).read_text(encoding="utf-8"))
    fields = [f.strip() for f in args.fields.split(",") if f.strip()]
    items = select_items(
        list(iter_entry_fields(document, args.language_key, fields)),
        read_keys(args.only),
    )
    role = get_role(args.role)
    requests = build_requests(items, role, args.language, args.model)
    print(
        f"{len(requests)} requests, model {args.model}, "
        f"estimated cost ${estimate_cost(requests):.2f} (batch price)"
    )
    if not (args.submit or args.collect or args.results_file):
        print("DRY RUN: nothing sent.")
        return 0

    if args.results_file:
        from anthropic.types.messages import MessageBatchIndividualResponse

        lines = Path(args.results_file).read_text(encoding="utf-8").splitlines()
        results = [MessageBatchIndividualResponse.model_validate_json(x) for x in lines]
        run = Path(args.results_file).stem.removeprefix("batch_results_")
    else:
        import anthropic

        client = anthropic.Anthropic()
        if args.submit:
            batch = client.messages.batches.create(requests=requests)
            print(f"submitted: {batch.id}")
            return 0

        batch = client.messages.batches.retrieve(args.collect)
        if batch.processing_status != "ended":
            print(f"not finished: {batch.processing_status} {batch.request_counts}")
            return 1
        results = client.messages.batches.results(args.collect)
        run = args.collect

    rows = parse_results(results, items, role)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    failed = sum(1 for r in rows if r["error"])
    print(
        f"wrote {len(rows)} rows to {out}: "
        f"{sum(len(r['findings']) for r in rows)} findings, {failed} failed, "
        f"{sum(r['input_tokens'] for r in rows)} input and "
        f"{sum(r['output_tokens'] for r in rows)} output tokens, "
        f"cache {sum(r['cache_write_tokens'] for r in rows)} written and "
        f"{sum(r['cache_read_tokens'] for r in rows)} read"
    )
    if args.ledger:
        entries = ledger_rows(rows, run, datetime.now().astimezone().date().isoformat())
        Path(args.ledger).write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries),
            encoding="utf-8",
        )
        print(f"wrote {len(entries)} pending findings to {args.ledger}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
