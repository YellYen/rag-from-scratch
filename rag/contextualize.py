"""Stage 7f: CONTEXTUAL CHUNK LABELS ("contextual retrieval").

When a document has no usable headings, a chunk like "The cap is $325 per
night in those cities" has no label saying what it's about. Here an LLM reads
the chunk together with the text around it and writes ONE situating sentence,
e.g. "From Northwind's travel expense policy, on hotel limits in high-cost
cities." That sentence is stored in chunk.context and embedded with the chunk
(see Chunk.embed_text), doing the job a heading would have done.

Cost: one LLM call per chunk at INDEX time (not per question).
We pass a window of surrounding text rather than the whole document, to keep
each call small enough for llama3.2 (whole-document context is better if your
model and budget allow it).
"""
from concurrent.futures import ThreadPoolExecutor

from rag.chunk import Chunk
from rag.generate import generate
from rag.load import Document

PROMPT = """<document_excerpt>
{window}
</document_excerpt>

Here is a chunk from that document:
<chunk>
{chunk}
</chunk>

Write ONE short sentence that situates this chunk within the document: which policy or
section it belongs to and what topic it covers, so it can be found by search.
Reply with only that sentence."""


def _window(doc: Document, chunk: Chunk, radius: int = 1500) -> str:
    pos = doc.text.find(chunk.text[:60])
    pos = max(pos, 0)
    return doc.text[max(0, pos - radius): pos + len(chunk.text) + radius]


def add_context(chunks: list[Chunk], docs: list[Document], workers: int = 4) -> list[Chunk]:
    by_source = {d.source: d for d in docs}

    def label(c: Chunk) -> str:
        prompt = PROMPT.format(window=_window(by_source[c.source], c), chunk=c.text)
        return generate([{"role": "user", "content": prompt}]).split("\n")[0].strip()

    with ThreadPoolExecutor(workers) as pool:
        contexts = list(pool.map(label, chunks))
    for c, ctx in zip(chunks, contexts):
        c.context = ctx
    return chunks
