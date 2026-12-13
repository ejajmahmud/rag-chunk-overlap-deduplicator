"""CLI entrypoint for rag-chunk-overlap-deduplicator."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import RetrievedChunk, deduplicate_chunks


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-chunk-overlap-deduplicator",
        description="Coalesce overlapping RAG chunks while preserving line provenance.",
    )
    parser.add_argument("--input", required=True, help="Path to JSON list of RetrievedChunk dicts.")
    parser.add_argument("--gap-tolerance", type=int, default=0, help="Allowed line gap between adjacent chunks.")
    parser.add_argument("--score-strategy", choices=["max", "sum", "rrf_boost"], default="max")
    args = parser.parse_args(argv)

    try:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        chunks = [RetrievedChunk(**item) for item in raw]
        report = deduplicate_chunks(
            chunks,
            gap_tolerance=args.gap_tolerance,
            score_strategy=args.score_strategy,
        )
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
