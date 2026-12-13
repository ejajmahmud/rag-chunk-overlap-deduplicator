"""Core overlap detection and contiguous span coalescing for RAG chunks."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved RAG chunk with line provenance."""

    chunk_id: str
    source_path: str
    start_line: int
    end_line: int
    text: str
    score: float = 0.0

    def __post_init__(self) -> None:
        if self.start_line < 1 or self.end_line < self.start_line:
            raise ValueError(f"Invalid line span [{self.start_line}, {self.end_line}] for {self.chunk_id!r}")


@dataclass(frozen=True)
class MergedSpanBlock:
    """Coalesced contiguous text block merged from one or more chunks."""

    source_path: str
    start_line: int
    end_line: int
    text: str
    score: float
    chunk_ids: Tuple[str, ...]
    merged_count: int


@dataclass(frozen=True)
class DeduplicationReport:
    """Result of RAG chunk overlap deduplication."""

    input_chunks: int
    output_blocks: int
    input_lines: int
    output_lines: int
    lines_saved: int
    blocks: Tuple[MergedSpanBlock, ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def find_line_overlap(lines_a: Sequence[str], lines_b: Sequence[str], min_overlap: int = 1) -> int:
    """Return length of longest suffix of lines_a matching a prefix of lines_b."""
    max_k = min(len(lines_a), len(lines_b))
    for k in range(max_k, min_overlap - 1, -1):
        if list(lines_a[-k:]) == list(lines_b[:k]):
            return k
    return 0


def _combine_scores(scores: Sequence[float], strategy: str) -> float:
    if not scores:
        return 0.0
    if strategy == "max":
        return max(scores)
    if strategy == "sum":
        return sum(scores)
    if strategy == "rrf_boost":
        best = max(scores)
        return round(best + 0.05 * (len(scores) - 1), 6)
    raise ValueError(f"Unsupported score_strategy: {strategy!r}")


def _stitch_lines(
    cur_start: int,
    cur_end: int,
    cur_lines: List[str],
    nxt: RetrievedChunk,
    gap_tolerance: int,
) -> Tuple[bool, int, int, List[str]]:
    nxt_lines = nxt.text.splitlines()
    # Case 1: line ranges overlap or are within gap_tolerance
    if nxt.start_line <= cur_end + 1 + gap_tolerance:
        if nxt.end_line <= cur_end:
            # Fully contained inside current span
            return True, cur_start, cur_end, cur_lines
        overlap_lines = max(0, cur_end - nxt.start_line + 1)
        if overlap_lines > 0 and overlap_lines <= len(nxt_lines):
            merged = cur_lines + nxt_lines[overlap_lines:]
            return True, cur_start, nxt.end_line, merged
        if nxt.start_line > cur_end + 1:
            # Contiguous within gap_tolerance; insert blank placeholder lines only if gap > 0
            gap = nxt.start_line - cur_end - 1
            merged = cur_lines + ([""] * gap) + nxt_lines
            return True, cur_start, nxt.end_line, merged
        merged = cur_lines + nxt_lines
        return True, cur_start, nxt.end_line, merged

    # Case 2: fallback text-suffix overlap even when line metadata drifted
    text_ov = find_line_overlap(cur_lines, nxt_lines, min_overlap=2)
    if text_ov > 0:
        merged = cur_lines + nxt_lines[text_ov:]
        return True, cur_start, max(cur_end, nxt.end_line), merged

    return False, cur_start, cur_end, cur_lines


def deduplicate_chunks(
    chunks: Sequence[RetrievedChunk],
    gap_tolerance: int = 0,
    score_strategy: str = "max",
) -> DeduplicationReport:
    """Coalesce overlapping or adjacent chunks from identical source files."""
    if gap_tolerance < 0:
        raise ValueError("gap_tolerance must be >= 0")

    grouped: Dict[str, List[RetrievedChunk]] = defaultdict(list)
    input_lines = 0
    for chunk in chunks:
        grouped[chunk.source_path].append(chunk)
        input_lines += len(chunk.text.splitlines())

    blocks: List[MergedSpanBlock] = []
    for source_path in sorted(grouped.keys()):
        ordered = sorted(grouped[source_path], key=lambda c: (c.start_line, c.end_line, -c.score))
        first = ordered[0]
        cur_start = first.start_line
        cur_end = first.end_line
        cur_lines = first.text.splitlines()
        cur_ids = [first.chunk_id]
        cur_scores = [first.score]

        for nxt in ordered[1:]:
            merged_ok, new_start, new_end, new_lines = _stitch_lines(
                cur_start, cur_end, cur_lines, nxt, gap_tolerance
            )
            if merged_ok:
                cur_start, cur_end, cur_lines = new_start, new_end, new_lines
                cur_ids.append(nxt.chunk_id)
                cur_scores.append(nxt.score)
            else:
                blocks.append(
                    MergedSpanBlock(
                        source_path=source_path,
                        start_line=cur_start,
                        end_line=cur_end,
                        text="\n".join(cur_lines),
                        score=_combine_scores(cur_scores, score_strategy),
                        chunk_ids=tuple(cur_ids),
                        merged_count=len(cur_ids),
                    )
                )
                cur_start = nxt.start_line
                cur_end = nxt.end_line
                cur_lines = nxt.text.splitlines()
                cur_ids = [nxt.chunk_id]
                cur_scores = [nxt.score]

        blocks.append(
            MergedSpanBlock(
                source_path=source_path,
                start_line=cur_start,
                end_line=cur_end,
                text="\n".join(cur_lines),
                score=_combine_scores(cur_scores, score_strategy),
                chunk_ids=tuple(cur_ids),
                merged_count=len(cur_ids),
            )
        )

    blocks.sort(key=lambda b: b.score, reverse=True)
    output_lines = sum(len(b.text.splitlines()) for b in blocks)
    return DeduplicationReport(
        input_chunks=len(chunks),
        output_blocks=len(blocks),
        input_lines=input_lines,
        output_lines=output_lines,
        lines_saved=max(0, input_lines - output_lines),
        blocks=tuple(blocks),
    )
