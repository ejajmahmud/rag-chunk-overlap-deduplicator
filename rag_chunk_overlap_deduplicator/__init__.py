"""RAG Chunk Overlap Deduplicator: coalesce overlapping retrieved chunks."""
from .core import (
    DeduplicationReport,
    MergedSpanBlock,
    RetrievedChunk,
    deduplicate_chunks,
    find_line_overlap,
)

__version__ = "0.1.0"
__all__ = [
    "DeduplicationReport",
    "MergedSpanBlock",
    "RetrievedChunk",
    "deduplicate_chunks",
    "find_line_overlap",
]
