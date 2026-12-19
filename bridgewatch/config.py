"""Load and validate ``config.json``.

All tunable values live in one file so that a run can be reproduced from the
committed config alone. Thresholds such as the head-on band or the safe CPA are
seamanship conventions, not rule text, so they are configuration, not code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

_REQUIRED_THRESHOLDS = {
    "safe_cpa_nm", "risk_cpa_nm", "risk_tcpa_max_min", "urgent_tcpa_min",
    "urgent_range_nm", "head_on_band_deg", "head_on_doubt_band_deg",
    "overtaking_sector_deg", "conflict_course_deg", "min_course_change_deg",
    "overtaking_doubt_band_deg", "steady_bearing_deg", "give_way_no_action_course_deg",
}


@dataclass(frozen=True)
class BackendConfig:
    name: str
    base_url: str
    model: str
    model_digest_prefix: str | None
    api_key_env: str | None


@dataclass(frozen=True)
class Config:
    backend: BackendConfig
    temperature: float
    seed: int
    request_timeout_s: float
    max_steps: int
    thresholds: dict[str, float]
    reasoning_effort: dict[str, str]
    max_questions: int


def load_config(path: Path = DEFAULT_CONFIG_PATH, backend: str | None = None) -> Config:
    """Read the config file. ``backend`` overrides the file's default backend."""
    raw = json.loads(Path(path).read_text())
    name = backend or raw["backend"]
    if name not in raw["backends"]:
        raise ValueError(f"Unknown backend {name!r}; expected one of {sorted(raw['backends'])}")
    b = raw["backends"][name]

    missing = _REQUIRED_THRESHOLDS - raw["thresholds"].keys()
    if missing:
        raise ValueError(f"config.json is missing thresholds: {sorted(missing)}")
    if not 1 <= int(raw["max_steps"]) <= 30:
        raise ValueError("max_steps must be between 1 and 30")

    return Config(
        backend=BackendConfig(
            name=name,
            base_url=b["base_url"],
            model=b["model"],
            model_digest_prefix=b.get("model_digest_prefix"),
            api_key_env=b.get("api_key_env"),
        ),
        temperature=float(raw["temperature"]),
        seed=int(raw["seed"]),
        request_timeout_s=float(raw["request_timeout_s"]),
        max_steps=int(raw["max_steps"]),
        thresholds={k: float(v) for k, v in raw["thresholds"].items()},
        reasoning_effort=dict(raw.get("reasoning_effort", {})),
        max_questions=int(raw.get("max_questions", 3)),
    )
