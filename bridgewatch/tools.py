"""Tool implementations, their JSON schemas, and tool-call validation.

Schemas live in ``prompts/tool_schemas.json`` (shipped as a prompt file). Every
tool call from the LLM goes through ``ToolBox.call``, which:

* rejects unknown tool names and malformed JSON arguments;
* checks required arguments, types and ranges;
* for ``compute_encounter_geometry``, checks the arguments against the
  validated report (or the radar plot) and rejects transcription errors;
* returns ``{"error": ...}`` that the model can act on, and counts the failure.

The tools read the validated report from memory, so the numbers the advice is
built on never come from the LLM's own arithmetic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import rules as rulebook
from .colregs import classify
from .config import PROJECT_ROOT, Config
from .geometry import encounter_geometry, plot_target, signed_diff, simulate_manoeuvre
from .guard import GuardDecision
from .memory import EncounterState

SCHEMAS: dict = json.loads((PROJECT_ROOT / "prompts" / "tool_schemas.json").read_text())
AGENT_TOOLS = ["compute_encounter_geometry", "classify_encounter", "lookup_rule", "simulate_manoeuvre",
               "bearing_trend", "plot_target", "submit_advisory"]


def openai_tools(names: list[str]) -> list[dict]:
    return [{"type": "function", "function": {"name": n, **SCHEMAS[n]}} for n in names]


def reference_inputs(state: EncounterState) -> dict | None:
    """The validated numbers the geometry must be built from (report, or plot if no course/speed)."""
    r = state.report
    brg = state.true_bearing()
    if r.get("own_heading") is None or r.get("own_speed") is None or brg is None or r.get("target_range_nm") is None:
        return None
    tc, ts, src = r.get("target_course"), r.get("target_speed"), "report"
    if (tc is None or ts is None) and state.plotted:
        tc, ts, src = state.plotted["target_course"], state.plotted["target_speed"], "radar plot"
    if tc is None or ts is None:
        return None
    return {"own_course": float(r["own_heading"]), "own_speed": float(r["own_speed"]),
            "target_bearing_true": brg, "target_range_nm": float(r["target_range_nm"]),
            "target_course": float(tc), "target_speed": float(ts), "motion_source": src}


def ensure_plot(state: EncounterState) -> None:
    """If the report has no target course/speed but two+ observations exist, plot it."""
    r = state.report
    if (r.get("target_course") is None or r.get("target_speed") is None) and len(state.observations) >= 2 \
            and r.get("own_heading") is not None and r.get("own_speed") is not None:
        try:
            p = plot_target(r["own_heading"], r["own_speed"],
                            [(o["time_min"], o["bearing_true"], o["range_nm"]) for o in state.observations])
            state.plotted = p.as_dict()
        except ValueError:
            state.plotted = None


def reference_geometry(state: EncounterState):
    ref = reference_inputs(state)
    if ref is None:
        return None
    return encounter_geometry(ref["own_course"], ref["own_speed"], ref["own_course"], ref["target_bearing_true"],
                              ref["target_range_nm"], ref["target_course"], ref["target_speed"])


def reference_classification(state: EncounterState, guard: GuardDecision, cfg: Config):
    g = reference_geometry(state)
    if g is None:
        return None, None
    c = classify(g, target_type=guard.effective_target_type, visibility=guard.visibility,
                 in_sight=guard.in_sight, history=state.observations, th=cfg.thresholds)
    return g, c


@dataclass
class ToolBox:
    state: EncounterState
    guard: GuardDecision
    cfg: Config
    invalid_calls: list[dict] = field(default_factory=list)

    def call(self, name: str, raw_args: str | dict | None) -> dict:
        if name not in SCHEMAS or name in ("submit_report",):
            return self._invalid(name, raw_args, f"Unknown tool {name!r}. Available: {', '.join(AGENT_TOOLS)}")
        try:
            args = raw_args if isinstance(raw_args, dict) else json.loads(raw_args or "{}")
        except json.JSONDecodeError as exc:
            return self._invalid(name, raw_args, f"Arguments are not valid JSON ({exc}). Send a JSON object.")
        if not isinstance(args, dict):
            return self._invalid(name, raw_args, "Arguments must be a JSON object.")
        missing = [k for k in SCHEMAS[name]["parameters"].get("required", []) if args.get(k) is None]
        if missing:
            return self._invalid(name, args, f"Missing required arguments: {missing}")
        try:
            return getattr(self, f"_t_{name}")(**{k: v for k, v in args.items()
                                                    if k in SCHEMAS[name]["parameters"]["properties"]})
        except (TypeError, ValueError) as exc:
            return self._invalid(name, args, f"Bad arguments: {exc}")

    def _invalid(self, name, args, msg) -> dict:
        self.invalid_calls.append({"tool": name, "args": args, "error": msg})
        return {"error": msg}

    # ------------------------------------------------------------------ tools

    def _t_compute_encounter_geometry(self, own_course, own_speed, target_bearing, bearing_reference,
                                      target_range_nm, target_course, target_speed) -> dict:
        vals = dict(own_course=float(own_course), own_speed=float(own_speed), target_bearing=float(target_bearing),
                    target_range_nm=float(target_range_nm), target_course=float(target_course),
                    target_speed=float(target_speed))
        for k in ("own_course", "target_bearing", "target_course"):
            if not 0 <= vals[k] <= 360:
                return self._invalid("compute_encounter_geometry", vals, f"{k} must be 0-360 degrees")
        ref = reference_inputs(self.state)
        if ref is None:
            return {"error": "The report does not yet have enough data for geometry (no target course/speed and "
                             "fewer than two observations). Call plot_target if there are two observations."}
        brg_true = (vals["own_course"] + vals["target_bearing"]) % 360 if bearing_reference == "relative" \
            else vals["target_bearing"] % 360
        mismatches = []
        for k, ref_k, tol, ang in (("own_course", "own_course", 0.6, True), ("own_speed", "own_speed", 0.25, False),
                                   ("target_bearing", "target_bearing_true", 0.6, True),
                                   ("target_range_nm", "target_range_nm", 0.06, False),
                                   ("target_course", "target_course", 1.5, True),
                                   ("target_speed", "target_speed", 0.4, False)):
            given = brg_true if k == "target_bearing" else vals[k]
            diff = abs(signed_diff(given, ref[ref_k])) if ang else abs(given - ref[ref_k])
            if diff > tol:
                mismatches.append(f"{k}={given:g} but the validated {ref['motion_source'] if 'target_c' in k or 'target_s' in k else 'report'} "
                                  f"gives {ref[ref_k]:.1f}")
        if mismatches:
            return self._invalid("compute_encounter_geometry", vals,
                                 "Arguments do not match the validated report: " + "; ".join(mismatches)
                                 + ". Use the report values (true bearing " + f"{ref['target_bearing_true']:.1f}).")
        g = encounter_geometry(ref["own_course"], ref["own_speed"], ref["own_course"], ref["target_bearing_true"],
                               ref["target_range_nm"], ref["target_course"], ref["target_speed"])
        self.state.geometry = g.as_dict()
        out = g.as_dict()
        out["target_motion_source"] = ref["motion_source"]
        return out

    def _t_classify_encounter(self) -> dict:
        if self.state.geometry is None:
            return {"error": "Call compute_encounter_geometry first."}
        _, c = reference_classification(self.state, self.guard, self.cfg)
        self.state.classification = c.as_dict()
        out = c.as_dict()
        out["target_type_used"] = self.guard.effective_target_type
        out["visibility_used"] = self.guard.visibility
        out["in_sight_used"] = self.guard.in_sight
        return out

    def _t_lookup_rule(self, rule) -> dict:
        try:
            res = rulebook.lookup(rule)
        except KeyError as exc:
            return self._invalid("lookup_rule", {"rule": rule}, str(exc))
        num = rulebook.parse_citation(res["rule"])[0]
        self.state.retrieved_rules.add(num)
        return res

    def _t_simulate_manoeuvre(self, alter_course_deg, new_speed_kn=None, delay_min=0) -> dict:
        ref = reference_inputs(self.state)
        if ref is None or self.state.geometry is None:
            return {"error": "Call compute_encounter_geometry first."}
        a = float(alter_course_deg)
        if not -180 <= a <= 180:
            return self._invalid("simulate_manoeuvre", {"alter_course_deg": a}, "alter_course_deg must be -180..180")
        if new_speed_kn is not None and not 0 <= float(new_speed_kn) <= 45:
            return self._invalid("simulate_manoeuvre", {"new_speed_kn": new_speed_kn}, "new_speed_kn must be 0-45")
        th = self.cfg.thresholds
        m = simulate_manoeuvre(ref["own_course"], ref["own_speed"], ref["target_bearing_true"], ref["target_range_nm"],
                               ref["target_course"], ref["target_speed"], alter_course_deg=a,
                               new_speed_kn=None if new_speed_kn is None else float(new_speed_kn),
                               delay_min=float(delay_min or 0), safe_cpa_nm=th["safe_cpa_nm"],
                               min_course_change_deg=th["min_course_change_deg"])
        out = m.as_dict()
        self.state.simulations.append({"alter_course_deg": a, "new_speed_kn": new_speed_kn, **out})
        return out

    def _t_bearing_trend(self) -> dict:
        obs = self.state.observations
        if len(obs) < 2:
            return {"observations": len(obs), "trend": "only one observation so far; take another bearing in a few minutes"}
        first, last = obs[0], obs[-1]
        dt = last["time_min"] - first["time_min"]
        db = signed_diff(last["bearing_true"], first["bearing_true"])
        dr = last["range_nm"] - first["range_nm"]
        steady = abs(db) < self.cfg.thresholds["steady_bearing_deg"]
        return {"observations": len(obs), "minutes_between_first_and_last": dt,
                "bearing_change_deg": round(db, 1), "range_change_nm": round(dr, 2),
                "bearing_steady": steady, "closing": dr < 0,
                "meaning": ("steady bearing and closing range: risk of collision (Rule 7(d)(i))" if steady and dr < 0
                            else "bearing changing appreciably" if not steady else "bearing steady but range not closing")}

    def _t_plot_target(self) -> dict:
        ensure_plot(self.state)
        if self.state.plotted is None:
            return {"error": "Need at least two timed bearing/range observations at least 1 minute apart."}
        return {**self.state.plotted, "note": "Assumes own ship held course and speed between observations."}
