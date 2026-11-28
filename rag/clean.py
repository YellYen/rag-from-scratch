"""Stage 7f: CLEAN messy text before chunking.

Three generic repairs (none of them knows anything specific about Northwind):

  1. Remove boilerplate: any line that repeats 3+ times in a document is
     almost certainly a page header/footer/disclaimer, not content.
     Plus lines that are just page numbers ("Page 7", "Page 7 of 31").
  2. Unwrap hard-wrapped lines: a line that is nearly full width (>= 60
     chars) was probably cut by the PDF export, so glue the next line back on.
  3. Recover headings: short standalone lines with no sentence punctuation
     are probably titles. ALL CAPS -> '# ', others -> '## '. This lets the
     heading-aware chunker work again (structure recovery, "approach 2").
"""
import re
from collections import Counter

from rag.load import Document

PAGE_NUMBER = re.compile(r"^\s*page \d+( of \d+)?\s*$", re.IGNORECASE)


def remove_boilerplate(lines: list[str]) -> list[str]:
    counts = Counter(l.strip() for l in lines if l.strip())
    return [l for l in lines
            if not (l.strip() and counts[l.strip()] >= 3) and not PAGE_NUMBER.match(l)]


def unwrap_and_recover_headings(lines: list[str], min_full: int = 60) -> list[str]:
    """One pass, two repairs:

    - CONTINUATION: if the previous PHYSICAL line was nearly full width, it was
      cut by the export, so this line belongs to the same sentence: glue it on.
      (We must check the original line's length, not the merged line's, or
      everything after the first long line gets glued together.)
    - TITLE: otherwise, a short line with no sentence punctuation is a heading.
    """
    out, prev_physical_len = [], 0
    for line in lines:
        s = line.strip()
        is_bullet = s.startswith("•")
        if s and prev_physical_len >= min_full and not is_bullet and out:
            out[-1] = out[-1].rstrip() + " " + s                      # continuation
        elif (s and len(s) <= min_full and not is_bullet
              and s[-1] not in ".,;:\"" and re.search(r"[A-Za-z]", s)):
            out.append(("# " if s.isupper() else "## ") + s)          # recovered title
        else:
            out.append(line)
        prev_physical_len = len(s)
    return out


def clean_document(doc: Document) -> Document:
    lines = doc.text.splitlines()
    lines = remove_boilerplate(lines)
    lines = unwrap_and_recover_headings(lines)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))   # collapse big gaps
    return Document(text=text, source=doc.source)
