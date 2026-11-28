"""Step 1 of indexing: LOAD.

Turn files on disk into plain Python objects: text plus metadata.
Everything downstream (chunking, embedding, search) only ever sees Documents,
so supporting a new format (PDF, DOCX, Excel...) means adding a loader here
and nothing else changes.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    text: str     # the full raw text of the file
    source: str   # where it came from, e.g. "02_expenses.md" (used for citations)


def load_documents(folder: str = "data/docs") -> list[Document]:
    """Read every .md / .txt file in `folder` into a Document."""
    docs = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            docs.append(Document(text=path.read_text(encoding="utf-8"),
                                 source=path.name))
        # Later: elif path.suffix == ".pdf": docs.append(load_pdf(path)) ...
    return docs
