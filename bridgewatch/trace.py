"""Run logging: a JSONL trace (machine-readable) and a transcript (human-readable).

Every step of every run is written as it happens: the guard's decision, each
LLM call (latency, tokens, the model's reasoning summary), each tool call with
its arguments and result, the verifier's verdict, and the final advisory.
Nothing is reconstructed after the fact, so the files are the evidence for the
report. API keys are never logged.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .config import PROJECT_ROOT

TRACE_DIR = PROJECT_ROOT / "outputs" / "traces"
RUN_DIR = PROJECT_ROOT / "outputs" / "runs"


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


class Trace:
    def __init__(self, run_id: str, subdir: str = "", echo: bool = False):
        self.run_id = run_id
        tdir, rdir = TRACE_DIR / subdir, RUN_DIR / subdir
        tdir.mkdir(parents=True, exist_ok=True)
        rdir.mkdir(parents=True, exist_ok=True)
        self.trace_path = tdir / f"{run_id}.jsonl"
        self.transcript_path = rdir / f"{run_id}.txt"
        self._t = self.trace_path.open("w")
        self._r = self.transcript_path.open("w")
        self.echo = echo
        self.t0 = time.perf_counter()
        self.events: list[dict] = []

    def log(self, event: str, **data) -> None:
        rec = {"t": round(time.perf_counter() - self.t0, 2), "event": event, **data}
        self.events.append(rec)
        self._t.write(json.dumps(rec, default=str) + "\n")
        self._t.flush()

    def say(self, text: str = "") -> None:
        self._r.write(text + "\n")
        self._r.flush()
        if self.echo:
            print(text)

    def close(self) -> None:
        self._t.close()
        self._r.close()
