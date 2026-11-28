"""Stage 7f: turn the clean handbook into a realistically MESSY corpus.

Simulates what you typically get from a real company's files, e.g. after
exporting a PDF to text:

  1. Everything merged into one big file (no per-topic files)
  2. Markdown structure gone: no '#' headings (titles become plain lines,
     document titles in ALL CAPS), bullets become '•'
  3. Hard line-wrapping at ~76 characters (sentences broken across lines)
  4. Some paragraph breaks lost (paragraphs run together)
  5. Repeated page headers, page numbers, and a confidentiality footer
     every "page"
  6. An OUTDATED duplicate of the HR & travel policies (2023 version) with
     conflicting numbers, in a separate file with an unhelpful name

Output: data/messy_docs/  (the clean data/docs/ is untouched)
Deterministic: same output every run (fixed random seed).
"""
import random
import re
import textwrap
from pathlib import Path

SRC, OUT = Path("data/docs"), Path("data/messy_docs")
WRAP = 76
LINES_PER_PAGE = 45
rng = random.Random(42)

PAGE_HEADER = "Northwind Outdoors | INTERNAL USE ONLY | Do not distribute"
FOOTER = ("This document is confidential and intended solely for employees of "
          "Northwind Outdoors. If you received it in error, please notify HR and "
          "delete all copies.")


def strip_markdown(md: str) -> list[str]:
    lines = []
    for line in md.splitlines():
        if line.startswith("# "):                      # document title -> ALL CAPS
            lines.append(line[2:].strip().upper())
        elif line.startswith("#"):                     # section titles -> plain line
            lines.append(line.lstrip("#").strip())
        elif line.startswith("- "):
            lines.append("• " + line[2:])
        else:
            lines.append(line.replace("**", ""))
    return lines


def hard_wrap(lines: list[str]) -> list[str]:
    out = []
    for line in lines:
        out.extend(textwrap.wrap(line, WRAP) if len(line) > WRAP else [line])
    return out


def drop_some_blank_lines(lines: list[str], p: float = 0.3) -> list[str]:
    return [l for l in lines if l.strip() or rng.random() > p]


def add_page_furniture(lines: list[str]) -> list[str]:
    """Insert header/footer/page number at paragraph breaks every ~45 lines."""
    out, since_break, page = [], 0, 1
    for line in lines:
        out.append(line)
        since_break += 1
        if since_break >= LINES_PER_PAGE and not line.strip():   # only at a blank line
            out += [*textwrap.wrap(FOOTER, WRAP), f"Page {page}", "", PAGE_HEADER, ""]
            page += 1
            since_break = 0
    return out


OLD_POLICY = """HUMAN RESOURCES AND TRAVEL POLICIES

Last updated: January 2023. Owner: People Operations.

Paid Time Off (PTO)

Full-time employees accrue paid time off based on their length of service:

- Years 0–2: 15 days of PTO per year
- Years 3–5: 20 days of PTO per year
- Years 6 and beyond: 24 days of PTO per year

PTO accrues every pay period. New hires can use PTO after completing their first 90 days of employment.

Sick Leave

Sick leave is separate from PTO. Every employee receives 8 paid sick days per year. Sick days do not carry over.

Parental Leave

Birth parents receive 12 weeks of fully paid parental leave. Non-birth parents receive 8 weeks of fully paid leave.

Meals

The daily meal allowance while traveling is $60 per day within the United States and $80 per day for international travel.

Hotels

The nightly hotel cap is $180 in standard cities. In high-cost cities (New York, San Francisco, London, Tokyo, and Zurich) the cap is $275 per night.

Ground Transportation

Rideshare and taxis are reimbursable. Personal car use is reimbursed at $0.58 per mile.
"""


def messify(md: str) -> str:
    lines = strip_markdown(md)
    lines = hard_wrap(lines)
    lines = drop_some_blank_lines(lines)
    return "\n".join(lines)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*"):
        f.unlink()

    # 1) one merged export of the whole (current) handbook
    merged = "\n\n".join(messify(p.read_text()) for p in sorted(SRC.glob("*.md")))
    lines = add_page_furniture([PAGE_HEADER, ""] + merged.splitlines())
    (OUT / "Northwind_Handbook_export.txt").write_text("\n".join(lines) + "\n")

    # 2) a stale duplicate nobody deleted
    (OUT / "HR_Travel_policies_FINAL_v2.txt").write_text(messify(OLD_POLICY) + "\n")

    for f in sorted(OUT.glob("*")):
        print(f"{f}: {len(f.read_text()):,} chars, {f.read_text().count(chr(10))} lines")
