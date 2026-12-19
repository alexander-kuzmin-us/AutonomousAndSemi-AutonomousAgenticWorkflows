"""Extract the International COLREGS rule text the agent cites into data/rules.json.

Source: U.S. Coast Guard, *Navigation Rules and Regulations Handbook*
(corrected 12 August 2024), a U.S. Government work in the public domain.
The handbook prints International and Inland rules on facing pages; the
International text is on the odd PDF pages, and the printed page number is
the PDF page number minus 9.

Usage:
    python -I data/extract_rules.py data/rules_raw/navrules_handbook_2024-08-12.pdf

The script checks the PDF's SHA-256 so the extracted text can be traced back
to one exact file. Only the rules in RULES_NEEDED are written.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pypdf

EXPECTED_SHA256 = "dcc7eb6d279be614a4fd4e18cbea6bbf55b44f0322ba0a0a07f2f0265dd633e2"
SOURCE_URL = ("https://navcen.uscg.gov/sites/default/files/pdf/navRules/Handbook/"
              "Nav%20Rules%20Handbook_Corrected_08-12-2024.pdf")
RULES_NEEDED = [2, 3, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18, 19]
FIRST_PDF_PAGE, LAST_PDF_PAGE = 11, 41   # International Rules 1-20, odd pages only
PAGE_OFFSET = 9                          # printed page = PDF page - 9

OUT = Path(__file__).resolve().parent / "rules.json"

_NOISE = re.compile(
    r"^(\d+|—INTERNATIONAL—|General|Steering and Sailing Rules|Lights and Shapes|"
    r"(PART|Part) [A-E].*|Section [IV]+.*|Rule \d+—CONTINUED)$"
)
_RULE_HEAD = re.compile(r"^Rule (\d+)$")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def page_lines(reader: pypdf.PdfReader):
    """Yield (printed_page, line) for the International pages, minus headers."""
    for pdf_page in range(FIRST_PDF_PAGE, LAST_PDF_PAGE + 1, 2):
        text = reader.pages[pdf_page - 1].extract_text() or ""
        in_heading = False  # a Part/Section heading can wrap onto a second line
        for raw in text.splitlines():
            line = raw.strip()
            if re.match(r"^(PART [A-E]|Section [IV]+)", line):
                in_heading = True
                continue
            if in_heading and not _RULE_HEAD.match(line):
                continue
            in_heading = False
            if not line or _NOISE.match(line):
                continue
            yield pdf_page - PAGE_OFFSET, line


def split_rules(lines) -> dict[int, dict]:
    rules: dict[int, dict] = {}
    current = None
    expect_title = False
    for page, line in lines:
        m = _RULE_HEAD.match(line)
        if m:
            current = int(m.group(1))
            rules[current] = {"title": "", "pages": [page], "lines": []}
            expect_title = True
            continue
        if current is None:
            continue
        r = rules[current]
        if expect_title:
            r["title"] = line
            expect_title = False
            continue
        if page not in r["pages"]:
            r["pages"].append(page)
        r["lines"].append(line)
    return rules


def join_paragraphs(lines: list[str]) -> list[str]:
    """Rejoin wrapped lines; a new paragraph starts at '(a)', '(i)' and so on."""
    paras: list[str] = []
    for line in lines:
        if re.match(r"^\(([a-z]|[ivx]+)\)", line) or not paras:
            paras.append(line)
        else:
            sep = "" if paras[-1].endswith("-") else " "
            paras[-1] = paras[-1] + sep + line
    return [re.sub(r"\s+", " ", p).strip() for p in paras]


def main(pdf_path: str) -> int:
    path = Path(pdf_path)
    digest = sha256(path)
    if digest != EXPECTED_SHA256:
        print(f"SHA-256 mismatch: got {digest}, expected {EXPECTED_SHA256}", file=sys.stderr)
        return 1

    rules = split_rules(page_lines(pypdf.PdfReader(str(path))))
    missing = [n for n in RULES_NEEDED if n not in rules]
    if missing:
        print(f"Rules not found: {missing}", file=sys.stderr)
        return 1

    out = {
        "source": {
            "title": "Navigation Rules and Regulations Handbook (corrected 12 August 2024)",
            "author": "U.S. Coast Guard, Navigation Center",
            "url": SOURCE_URL,
            "sha256": digest,
            "part": "International Regulations (72 COLREGS), as printed in the handbook",
            "licence": "U.S. Government work, public domain",
        },
        "rules": {
            str(n): {
                "number": n,
                "title": rules[n]["title"],
                "handbook_pages": rules[n]["pages"],
                "paragraphs": join_paragraphs(rules[n]["lines"]),
            }
            for n in RULES_NEEDED
        },
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(RULES_NEEDED)} rules to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "data/rules_raw/navrules_handbook_2024-08-12.pdf"))
