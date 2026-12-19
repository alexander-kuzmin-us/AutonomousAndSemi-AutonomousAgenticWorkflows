# Rule text: source and extraction

`data/rules.json` holds the text of the International Regulations for Preventing
Collisions at Sea (72 COLREGS) that the agent may cite. The `lookup_rule` tool
returns text from this file only, so every rule quotation in the agent's advice
can be traced to one page of one source document.

## Source

- **Document:** U.S. Coast Guard, Navigation Center. *Navigation Rules and
  Regulations Handbook*, corrected 12 August 2024.
- **URL:** <https://navcen.uscg.gov/sites/default/files/pdf/navRules/Handbook/Nav%20Rules%20Handbook_Corrected_08-12-2024.pdf>
- **Downloaded:** 2026-11-28 (7,544,434 bytes, 202 PDF pages).
- **SHA-256:** `dcc7eb6d279be614a4fd4e18cbea6bbf55b44f0322ba0a0a07f2f0265dd633e2`
- **Licence:** U.S. Government work, public domain (17 U.S.C. § 105).
- The PDF itself is not committed (`data/rules_raw/` is in `.gitignore`).
  Download it from the URL above to re-run the extraction.

## What was extracted

International Rules 2, 3, 5, 6, 7, 8 and 13–19: responsibility, definitions,
look-out, safe speed, risk of collision, action to avoid collision, the
steering and sailing rules for vessels in sight of one another, and conduct in
restricted visibility. Inland Rules are out of scope: the agent is limited to
waters seaward of the COLREGS demarcation lines (33 CFR Part 80).

The handbook prints the International and Inland text on facing pages. The
International text is on the odd PDF pages; the printed page number is the
PDF page number minus 9. `handbook_pages` in `rules.json` gives printed page
numbers.

## How

```bash
python -I data/extract_rules.py data/rules_raw/navrules_handbook_2024-08-12.pdf
```

The script checks the SHA-256, reads the International pages with `pypdf`,
removes running headers and Part/Section headings, splits the text at each
`Rule N` heading, and rejoins wrapped lines into one string per
sub-paragraph, for example `(a)` or `(ii)`.

## Checks (2026-11-28)

- 89 of 91 paragraphs match the source page text word for word after
  whitespace normalisation. The other two differ only where a hyphenated word
  ("non-displacement", "give-way") was split across a line, and the join is
  correct.
- Key phrases checked by hand: Rule 7(a) "any doubt", Rule 8(b) "a succession
  of small alterations", Rule 13(b) "22.5° abaft her beam", Rule 14(a) "alter
  her course to starboard", Rule 15 "avoid crossing ahead", Rule 17(c) "not
  alter course to port for a vessel on her own port side", Rule 19(d)(ii)
  "towards a vessel abeam or abaft the beam".
- International rather than Inland text: the International Rule 15 has no
  "crossing a river" paragraph, which only the Inland Rule 15(b) contains.
