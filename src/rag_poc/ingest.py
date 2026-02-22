from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from .chunking import chunk_text
from .utils import ensure_dir, write_jsonl


# ---------------------------------------------------------------------------
# Text ingestion
# ---------------------------------------------------------------------------


def _read_txt(fp: Path) -> str:
    return fp.read_text(encoding="utf-8", errors="ignore")


# ---------------------------------------------------------------------------
# PDF ingestion (optional — requires pypdf)
# ---------------------------------------------------------------------------


def _read_pdf(fp: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError("Install pypdf: pip install pypdf") from exc

    reader = PdfReader(str(fp))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n".join(pages)


# ---------------------------------------------------------------------------
# Main ingest function
# ---------------------------------------------------------------------------


def ingest_dir(
    raw_dir: Path,
    processed_dir: Path,
    chunk_size: int,
    overlap: int,
    extensions: tuple[str, ...] = (".txt", ".md", ".pdf"),
) -> Path:
    """
    Reads documents from *raw_dir*, chunks them, and writes a JSONL dataset.

    Each row:
        { "id": str, "source": str, "chunk_id": int, "text": str }

    Args:
        raw_dir: Directory containing source documents.
        processed_dir: Where to write chunks.jsonl.
        chunk_size: Characters per chunk.
        overlap: Overlap between consecutive chunks.
        extensions: File extensions to ingest.

    Returns:
        Path to the written chunks.jsonl.
    """
    ensure_dir(processed_dir)
    out_path = processed_dir / "chunks.jsonl"

    rows: list[dict] = []
    files = sorted(
        f for ext in extensions for f in raw_dir.glob(f"*{ext}")
    )

    if not files:
        raise FileNotFoundError(
            f"No documents found in {raw_dir} with extensions {extensions}"
        )

    doc_id = 0
    for fp in tqdm(files, desc="Ingesting"):
        doc_id += 1
        suffix = fp.suffix.lower()

        if suffix == ".pdf":
            text = _read_pdf(fp)
        else:
            text = _read_txt(fp)

        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for k, ch in enumerate(chunks):
            rows.append(
                {
                    "id": f"doc{doc_id}_c{k}",
                    "source": fp.name,
                    "chunk_id": k,
                    "text": ch,
                }
            )

    write_jsonl(out_path, rows)
    print(f"[OK] Ingested {doc_id} docs -> {len(rows)} chunks -> {out_path}")
    return out_path
