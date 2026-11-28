"""Step 2 of indexing: CHUNK.

Split Documents into small, self-contained pieces that can each be embedded
and retrieved on their own. Two strategies, so you can compare them:

  "fixed"    - cut every N characters, ignoring structure (the naive baseline)
  "headings" - split on Markdown headings first, then recursively split any
               section that is still too long on paragraph / line / sentence
               boundaries, with overlap between neighbouring chunks.

Sizes are in CHARACTERS for simplicity (rule of thumb: ~4 characters = 1 token).
"""
from dataclasses import dataclass

from rag.load import Document

# Try to split on the biggest natural boundary first, then smaller ones.
SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    id: str        # unique id, e.g. "02_expenses.md#3"
    source: str    # file it came from
    heading: str   # section path, e.g. "Travel & Expense Policy > Hotels"
    text: str      # the chunk's own text
    context: str = ""  # optional LLM-written situating sentence (Stage 7f)

    @property
    def embed_text(self) -> str:
        """What we actually embed: heading path + context + text.

        A chunk saying "The cap is $325 per night" is ambiguous on its own;
        prefixing "Travel & Expense Policy > Hotels" tells the embedding
        model what it's about.
        """
        return "\n\n".join(p for p in (self.heading, self.context, self.text) if p)


# --------------------------------------------------------------------------
# Strategy 1: fixed-size (naive)
# --------------------------------------------------------------------------
def fixed_chunks(doc: Document, size: int, overlap: int) -> list[Chunk]:
    step = max(size - overlap, 1)
    pieces = [doc.text[i:i + size] for i in range(0, len(doc.text), step)]
    return [Chunk(f"{doc.source}#{n}", doc.source, "", p.strip())
            for n, p in enumerate(pieces) if p.strip()]


# --------------------------------------------------------------------------
# Strategy 2: heading-aware + recursive
# --------------------------------------------------------------------------
def split_by_headings(text: str) -> list[tuple[str, str]]:
    """Return [(heading_path, section_text), ...] for a Markdown document.

    Tracks nested headings, so a "### Ridgeline 2" under "## Tents" under
    "# Product Catalog" gets the path "Product Catalog > Tents > Ridgeline 2".
    """
    sections = []
    stack: list[tuple[int, str]] = []   # (level, title) of the current headings
    lines: list[str] = []

    def flush():
        body = "\n".join(lines).strip()
        if body:  # skip headings that have no text of their own
            sections.append((" > ".join(t for _, t in stack), body))
        lines.clear()

    for line in text.splitlines():
        if line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            title = line.lstrip("#").strip()
            while stack and stack[-1][0] >= level:  # pop siblings / deeper
                stack.pop()
            stack.append((level, title))
        else:
            lines.append(line)
    flush()
    return sections


def _split_recursive(text: str, size: int, separators: list[str]) -> list[str]:
    """Break text into pieces <= size, preferring the largest separator."""
    if len(text) <= size:
        return [text]
    if not separators:  # no boundary left: hard cut
        return [text[i:i + size] for i in range(0, len(text), size)]
    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    pieces = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")  # keep the separator
        if len(piece) <= size:
            pieces.append(piece)
        else:
            pieces.extend(_split_recursive(piece, size, rest))
    return pieces


def _merge_with_overlap(pieces: list[str], size: int, overlap: int) -> list[str]:
    """Greedily pack small pieces into chunks <= size.

    When a chunk is full, the last few pieces (up to `overlap` characters)
    are carried into the next chunk, so a sentence near a boundary appears
    in both and isn't cut off from its context.
    """
    chunks, current, length = [], [], 0
    for piece in pieces:
        if current and length + len(piece) > size:
            chunks.append("".join(current).strip())
            # drop pieces from the front until only the overlap tail remains
            while current and (length > overlap or length + len(piece) > size):
                length -= len(current.pop(0))
        current.append(piece)
        length += len(piece)
    if current:
        chunks.append("".join(current).strip())
    return [c for c in chunks if c]


def heading_chunks(doc: Document, size: int, overlap: int) -> list[Chunk]:
    chunks = []
    for heading, body in split_by_headings(doc.text):
        pieces = _split_recursive(body, size, SEPARATORS)
        for text in _merge_with_overlap(pieces, size, overlap):
            chunks.append(Chunk(f"{doc.source}#{len(chunks)}", doc.source, heading, text))
    return chunks


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Strategy 3: semantic (Stage 7f) - cut where the MEANING changes
# --------------------------------------------------------------------------
def semantic_chunks(doc: Document, size: int, overlap: int) -> list[Chunk]:
    """Split into sentences, embed each one, and start a new chunk wherever two
    neighbouring sentences are unusually dissimilar (a likely topic change),
    or when the chunk would exceed `size`. Needs no headings at all."""
    import re
    import numpy as np
    from rag.embed import embed

    text = " ".join(doc.text.split())                      # undo hard wrapping
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) < 2:
        return [Chunk(f"{doc.source}#0", doc.source, "", text)] if text else []
    vecs = embed(sentences)
    sims = np.sum(vecs[:-1] * vecs[1:], axis=1)            # similarity to the next sentence
    threshold = np.percentile(sims, 25)                     # bottom quarter = topic shifts

    chunks, current = [], [sentences[0]]
    for sentence, sim in zip(sentences[1:], sims):
        too_long = len(" ".join(current)) + len(sentence) > size
        if sim < threshold or too_long:
            chunks.append(" ".join(current))
            current = []
        current.append(sentence)
    chunks.append(" ".join(current))
    return [Chunk(f"{doc.source}#{n}", doc.source, "", c) for n, c in enumerate(chunks)]


# --------------------------------------------------------------------------
def chunk_documents(docs: list[Document], size: int = 500, overlap: int = 80,
                    strategy: str = "headings") -> list[Chunk]:
    fn = {"headings": heading_chunks, "fixed": fixed_chunks,
          "semantic": semantic_chunks}[strategy]
    return [c for doc in docs for c in fn(doc, size, overlap)]
