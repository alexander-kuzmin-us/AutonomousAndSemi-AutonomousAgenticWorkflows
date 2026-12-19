"""Limited memory: one bounded, inspectable state object per encounter.

``EncounterState`` holds four things, each with a cap:

* the current validated target report (latest values, with their sources);
* the observation history (last ``MAX_OBSERVATIONS`` timed bearings/ranges),
  used for the steady-bearing test of Rule 7(d) and for ``plot_target``;
* questions asked, answers received and assumptions made (no silent defaults);
* per-episode working state: tool results, rules retrieved, manoeuvres
  simulated, the verifier's verdicts and the advisories already given.

The LLM never sees the raw conversation history. Each reasoning turn starts
from ``summary_for_llm()``, a compact rendering of this state, so memory stays
bounded however long the encounter runs (the "conversation window" is the
state summary plus the current turn's messages).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

MAX_OBSERVATIONS = 6
MAX_ADVISORIES = 3

REPORT_FIELDS = [
    "own_heading", "own_speed", "target_bearing", "bearing_reference", "target_range_nm",
    "target_course", "target_speed", "course_speed_source", "arpa_tracked_min",
    "ais_course", "ais_speed", "ais_status", "target_type", "lights_seen",
    "visibility", "in_sight", "observation_time_min", "vessels_involved", "waters",
    "own_vessel_type",
]


@dataclass
class EncounterState:
    report: dict = field(default_factory=dict)
    observations: list[dict] = field(default_factory=list)
    questions_asked: list[str] = field(default_factory=list)
    answers: dict = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    plotted: dict | None = None
    # per-episode working state
    retrieved_rules: set[str] = field(default_factory=set)
    simulations: list[dict] = field(default_factory=list)
    geometry: dict | None = None
    classification: dict | None = None
    advisories: list[dict] = field(default_factory=list)
    oow_feedback: list[str] = field(default_factory=list)
    # Set by the agent when the guard decides to treat an unconfirmed bearing as true. Kept as a flag
    # (the report still says "unknown") so the assumption is listed again on every later turn.
    bearing_assumed_true: bool = False
    # True when the latest bearing/range came without a new time: it is kept out of the observation
    # history (it must not overwrite the earlier fix) and the guard asks for the elapsed time.
    time_unknown: bool = False

    def merge_report(self, new: dict) -> None:
        """Update the report with newly extracted values (None means 'not given')."""
        for k in REPORT_FIELDS:
            if new.get(k) is not None:
                self.report[k] = new[k]
        self.add_observation()

    def true_bearing(self) -> float | None:
        r = self.report
        if r.get("target_bearing") is None:
            return None
        ref = r.get("bearing_reference")
        if ref not in ("true", "relative"):
            if not self.bearing_assumed_true:
                return None
            ref = "true"
        if ref == "true":
            return float(r["target_bearing"]) % 360
        if r.get("own_heading") is None:
            return None
        return (float(r["own_heading"]) + float(r["target_bearing"])) % 360

    def add_observation(self) -> None:
        b, rng = self.true_bearing(), self.report.get("target_range_nm")
        if b is None or rng is None:
            return
        t_raw = self.report.get("observation_time_min")
        obs = {"time_min": float(t_raw or 0.0), "bearing_true": round(b, 1), "range_nm": float(rng),
               "target_course": self.report.get("target_course")}
        if not self.observations:
            self.observations.append(obs)
            self.time_unknown = False
            return
        last = self.observations[-1]
        moved = abs(((obs["bearing_true"] - last["bearing_true"] + 180) % 360) - 180) > 0.05 or \
            abs(obs["range_nm"] - last["range_nm"]) > 0.005
        same_or_no_time = t_raw is None or obs["time_min"] <= last["time_min"] + 1e-6
        if same_or_no_time and moved:
            # A new fix without a later time: the elapsed time is unknown. Overwriting the earlier
            # fix would erase the bearing history that Rules 7(d) and 17 depend on, so keep it out
            # of the history and let the guard ask how much time has passed.
            self.time_unknown = True
            return
        self.time_unknown = False
        if same_or_no_time:
            self.observations[-1] = obs          # same moment, same fix: refresh, do not duplicate
        else:
            self.observations.append(obs)
        self.observations = self.observations[-MAX_OBSERVATIONS:]

    def new_episode(self) -> None:
        """Reset the per-turn working state; keep report, history and Q&A."""
        self.retrieved_rules = set()
        self.simulations = []
        self.geometry = None
        self.classification = None

    def remember_advisory(self, adv: dict) -> None:
        self.advisories = (self.advisories + [adv])[-MAX_ADVISORIES:]

    def summary_for_llm(self) -> str:
        prev = [{"action": a.get("recommended_action"), "role": a.get("own_role"),
                 "accepted_by_oow": a.get("oow_decision")} for a in self.advisories]
        return json.dumps({
            "validated_report": self.report,
            "observation_history": self.observations,
            "radar_plot": self.plotted,
            "assumptions": self.assumptions,
            "source_conflicts": self.conflicts,
            "questions_and_answers": self.answers,
            "previous_advice": prev,
            "oow_feedback": self.oow_feedback,
        }, indent=1, default=str)

    def snapshot(self) -> dict:
        """Everything, for the trace (sets turned into lists)."""
        return {
            "report": self.report, "observations": self.observations,
            "questions_asked": self.questions_asked, "answers": self.answers,
            "assumptions": self.assumptions, "conflicts": self.conflicts, "plotted": self.plotted,
            "retrieved_rules": sorted(self.retrieved_rules), "simulations": self.simulations,
            "classification": self.classification, "advisories": self.advisories,
        }
