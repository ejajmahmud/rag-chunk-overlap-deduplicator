"""Unit tests for rag_chunk_overlap_deduplicator."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from rag_chunk_overlap_deduplicator import (
    RetrievedChunk,
    deduplicate_chunks,
    find_line_overlap,
)
from rag_chunk_overlap_deduplicator.cli import main


class TestRagChunkOverlapDeduplicator(unittest.TestCase):
    def test_merge_overlapping_and_contained_chunks(self) -> None:
        chunks = [
            RetrievedChunk("c1", "src/a.py", 1, 4, "l1\nl2\nl3\nl4", score=0.8),
            RetrievedChunk("c2", "src/a.py", 3, 6, "l3\nl4\nl5\nl6", score=0.9),
            RetrievedChunk("c3", "src/a.py", 2, 3, "l2\nl3", score=0.7),
            RetrievedChunk("c4", "src/b.py", 1, 2, "x1\nx2", score=0.5),
        ]
        report = deduplicate_chunks(chunks, score_strategy="rrf_boost")
        self.assertEqual(report.input_chunks, 4)
        self.assertEqual(report.output_blocks, 2)
        self.assertEqual(report.lines_saved, 4)
        top = report.blocks[0]
        self.assertEqual(top.source_path, "src/a.py")
        self.assertEqual((top.start_line, top.end_line), (1, 6))
        self.assertEqual(top.text, "l1\nl2\nl3\nl4\nl5\nl6")
        self.assertEqual(top.chunk_ids, ("c1", "c3", "c2"))

    def test_disjoint_and_gap_tolerance(self) -> None:
        chunks = [
            RetrievedChunk("c1", "doc.md", 1, 2, "a\nb", score=0.6),
            RetrievedChunk("c2", "doc.md", 4, 5, "d\ne", score=0.7),
        ]
        disjoint = deduplicate_chunks(chunks, gap_tolerance=0)
        self.assertEqual(disjoint.output_blocks, 2)
        joined = deduplicate_chunks(chunks, gap_tolerance=1)
        self.assertEqual(joined.output_blocks, 1)
        self.assertEqual(joined.blocks[0].text, "a\nb\n\nd\ne")

    def test_find_line_overlap_and_validation(self) -> None:
        self.assertEqual(find_line_overlap(["a", "b", "c"], ["b", "c", "d"]), 2)
        with self.assertRaises(ValueError):
            RetrievedChunk("bad", "a.py", 5, 3, "oops")

    def test_cli_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "chunks.json"
            inp.write_text(
                json.dumps(
                    [
                        {"chunk_id": "1", "source_path": "f.py", "start_line": 1, "end_line": 2, "text": "a\nb", "score": 0.9},
                        {"chunk_id": "2", "source_path": "f.py", "start_line": 2, "end_line": 3, "text": "b\nc", "score": 0.8},
                    ]
                ),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main(["--input", str(inp), "--score-strategy", "sum"])
            self.assertEqual(rc, 0)
            data = json.loads(out.getvalue())
            self.assertEqual(data["output_blocks"], 1)
            self.assertAlmostEqual(data["blocks"][0]["score"], 1.7)

            err = io.StringIO()
            with redirect_stderr(err):
                rc_err = main(["--input", str(Path(tmp) / "missing.json")])
            self.assertEqual(rc_err, 1)


if __name__ == "__main__":
    unittest.main()
