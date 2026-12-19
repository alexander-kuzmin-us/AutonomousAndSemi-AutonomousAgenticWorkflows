"""Rule store: the only source of rule text the agent may quote.

``lookup`` accepts a rule number ("17"), a sub-paragraph ("17(a)(ii)", "19(d)")
or a keyword ("head-on", "restricted visibility"). The verifier uses
``parse_citation`` to check that every rule the LLM cites was actually
retrieved in the episode (citation grounding).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from .config import PROJECT_ROOT

RULES_PATH = PROJECT_ROOT / "data" / "rules.json"

_CITE = re.compile(r"(?:Rule\s*)?(\d{1,2})((?:\([a-z]\))?(?:\((?:i|ii|iii|iv|v|vi)\))?)", re.I)

KEYWORDS = {
    "responsibility": "2", "definition": "3", "look-out": "5", "lookout": "5",
    "safe speed": "6", "risk of collision": "7", "action to avoid": "8",
    "overtaking": "13", "head-on": "14", "head on": "14", "crossing": "15",
    "give-way": "16", "give way": "16", "stand-on": "17", "stand on": "17",
    "responsibilities between": "18", "fishing": "18", "not under command": "18",
    "restricted visibility": "19", "fog": "19",
}


@lru_cache(maxsize=1)
def load_rules(path: Path = RULES_PATH) -> dict:
    return json.loads(Path(path).read_text())


def available() -> list[str]:
    return list(load_rules()["rules"].keys())


def parse_citation(text: str) -> tuple[str, str] | None:
    """'Rule 17(a)(ii)' -> ('17', '(a)(ii)'); returns None if no rule number is found."""
    m = _CITE.search(str(text))
    if not m:
        return None
    return m.group(1), m.group(2).lower()


def _paragraphs_for(rule: dict, sub: str) -> list[str]:
    """Return the paragraphs of a sub-rule, e.g. '(a)(ii)' or '(d)'."""
    if not sub:
        return rule["paragraphs"]
    letter = re.match(r"\(([a-z])\)", sub)
    roman = re.search(r"\(([ivx]+)\)$", sub) if sub.count("(") == 2 else None
    out, inside = [], False
    for p in rule["paragraphs"]:
        m = re.match(r"\(([a-z])\)", p)
        if m and not re.match(r"\((?:i|ii|iii|iv|v|vi)\)", p):
            inside = letter is not None and m.group(1) == letter.group(1)
        if inside:
            out.append(p)
    if roman and out:
        head = out[0]
        picked = [p for p in out if p.startswith(f"({roman.group(1)})") or f"({roman.group(1)})" in p[:12]]
        return [head] + [p for p in picked if p != head] if picked else out
    return out


def lookup(query: str) -> dict:
    """Rule text for a number, sub-paragraph or keyword. Raises KeyError if unknown."""
    data = load_rules()
    q = str(query).strip()
    cite = parse_citation(q)
    if cite is None:
        low = q.lower()
        num = next((n for k, n in KEYWORDS.items() if k in low), None)
        if num is None:
            raise KeyError(f"No rule matches {query!r}. Available rules: {', '.join(available())}")
        cite = (num, "")
    num, sub = cite
    if num not in data["rules"]:
        raise KeyError(f"Rule {num} is not in this agent's rule set (available: {', '.join(available())})")
    rule = data["rules"][num]
    paras = _paragraphs_for(rule, sub) or rule["paragraphs"]
    return {
        "rule": f"Rule {num}{sub}",
        "title": rule["title"],
        "text": " ".join(paras),
        "handbook_pages": rule["handbook_pages"],
        "source": "USCG Navigation Rules and Regulations Handbook (2024), International",
    }
