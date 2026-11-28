"""Stage 7f: DEDUPLICATE conflicting versions of the same content.

The trick reuses the Stage 3 lesson: embeddings barely notice numbers, so
"18 days of PTO" and "15 days of PTO" score ~0.99 similar. That's bad for
answering, but PERFECT for spotting two versions of the same paragraph.

  1. Find each document's date ("Last updated: March 2026") -> doc version
  2. For every pair of chunks from DIFFERENT documents with similarity >=
     threshold, they're versions of the same text: drop the one from the
     older document.

Chunks from an undated document are never dropped (we can't tell which is newer).
"""
import re
from datetime import datetime

import numpy as np

from rag.chunk import Chunk
from rag.load import Document

DATE = re.compile(r"(?:last updated|updated|effective)[:\s]+([A-Z][a-z]+ \d{4})", re.IGNORECASE)


def document_date(doc: Document) -> datetime | None:
    dates = []
    for m in DATE.finditer(doc.text):
        try:
            dates.append(datetime.strptime(m.group(1), "%B %Y"))
        except ValueError:
            pass
    return max(dates) if dates else None


def dedup_versions(chunks: list[Chunk], vectors: np.ndarray, docs: list[Document],
                   threshold: float = 0.84, verbose: bool = True):
    # 0.84 was calibrated by inspecting real old/new pairs in this corpus
    # (they scored 0.85-0.95). Too low -> unrelated chunks get dropped;
    # too high -> stale versions survive. Calibrate on your own data.
    dates = {d.source: document_date(d) for d in docs}
    sims = vectors @ vectors.T
    drop = set()
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            a, b = chunks[i], chunks[j]
            if a.source == b.source or sims[i, j] < threshold:
                continue
            da, db = dates[a.source], dates[b.source]
            if da and db and da != db:
                older = i if da < db else j
                drop.add(older)
                if verbose:
                    o, n = (a, b) if older == i else (b, a)
                    print(f"   dedup: sim {sims[i, j]:.3f}  dropping {o.id} "
                          f"(older: {dates[o.source]:%b %Y}) in favour of {n.id}")
    keep = [i for i in range(len(chunks)) if i not in drop]
    return [chunks[i] for i in keep], vectors[keep]
