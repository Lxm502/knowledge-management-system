"""Metadata extraction for documents."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path


def generate_doc_id(file_path: Path, content: str) -> str:
    """Generate a deterministic document ID from file path and content hash."""
    key = f"{file_path.resolve()}:{hashlib.md5(content.encode()).hexdigest()}"
    return hashlib.sha256(key.encode()).hexdigest()[:20]


def extract_metadata(file_path: Path) -> dict:
    """Extract basic metadata from a file."""
    stat = file_path.stat()
    return {
        "source": str(file_path.resolve()),
        "filename": file_path.name,
        "file_type": file_path.suffix.lstrip("."),
        "size_bytes": stat.st_size,
        "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
    }
