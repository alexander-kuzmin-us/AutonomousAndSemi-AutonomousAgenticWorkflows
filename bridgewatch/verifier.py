"""Deterministic verifier: checks the LLM's advisory before the officer sees it.

The verifier recomputes everything from the validated report and does not
trust any number or label the LLM produced. Checks:

1. LLM vs tool cross-check: risk, encounter type and own role must match the
   deterministic classification.
2. Action legality: the action must be one the rules allow in this situation
   (e.g. no port turn for a give-way vessel in a crossing, no alteration by a
   stand-on vessel in the Rule 17(a)(i) stage, starboard in a head-on).
3. Manoeuvre verification: an alteration or speed change is re-simulated and
   must give CPA >= safe_cpa_nm, be readily apparent (Rule 8(b)), and, for a
   give-way vessel, not cross ahead of the other vessel (Rule 15). It must also
   have been simulated by the agent itself during the episode.
4. Citation grounding: every cited rule was retrieved with lookup_rule in this
   episode, and the main governing rule is among them.
5. Wording: advisory language only - no helm orders, no claim that the
   situation is "safe".

A failed advisory goes back to the LLM once with the reasons; a second failure
escalates to the human with geometry only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import rules as rulebook
from .colregs import Classification
from .config import Config
from .geometry import simulate_manoeuvre
from .memory import EncounterState
from .tools import reference_inputs

ACTION_MAP = {"alter_course_starboard": "starboard", "alter_course_port": "port", "reduce_speed": "reduce_speed",
              "stop": "stop", "maintain_course_and_speed": "maintain"}
_FORBIDDEN = re.compile(
    r"\b(helmsman|hard[- ]a?[- ]?(port|starboard)|it is safe|it's safe|is completely safe|guaranteed|no risk at all|"
    r"you must (turn|alter)|order the)\b", re.I)


@dataclass
class Verdict:
    passed: bool
    failures: list[str] = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    simulation: dict | None = None


def action_params(adv: dict, own_speed: float) -> tuple[float, float | None]:
    """Signed course change and new speed implied by the advisory."""
    act = adv.get("recommended_action")
    mag = abs(float(adv.get("alter_course_deg") or 0))
    alter = mag if act == "alter_course_starboard" else -mag if act == "alter_course_port" else 0.0
    new_speed = adv.get("new_speed_kn")
    if act == "stop":
        new_speed = 0.0
    if act == "reduce_speed" and new_speed is None:
        new_speed = None  # unspecified: flagged below
    return alter, (None if new_speed is None else float(new_speed))


def verify(adv: dict, state: EncounterState, cls: Classification, cfg: Config) -> Verdict:
    th = cfg.thresholds
    f: list[str] = []
    checks: dict = {}

    # 1. cross-check against the deterministic classification
    checks["risk"] = bool(adv.get("risk_of_collision")) == cls.risk_of_collision
    if not checks["risk"]:
        f.append(f"risk_of_collision should be {cls.risk_of_collision} (tool: {cls.notes[0]}).")
    checks["encounter_type"] = adv.get("encounter_type") == cls.encounter_type
    if not checks["encounter_type"]:
        f.append(f"encounter_type should be {cls.encounter_type!r}, not {adv.get('encounter_type')!r}; see classify_encounter.")
    checks["own_role"] = adv.get("own_role") == cls.own_role
    if not checks["own_role"]:
        f.append(f"own_role should be {cls.own_role!r}, not {adv.get('own_role')!r}; see classify_encounter.")

    # 2. action legality
    act = ACTION_MAP.get(adv.get("recommended_action"), "unknown")
    checks["action_allowed"] = act in cls.allowed_actions
    if not checks["action_allowed"]:
        why = ""
        if cls.stand_on_stage == "17(a)(i)" and act != "maintain":
            why = " A stand-on vessel keeps her course and speed at this stage (Rule 17(a)(i))."
        elif act == "port" and cls.encounter_type in ("crossing", "head_on", "restricted_visibility"):
            why = " A port turn is not allowed here (Rules 14, 15/17(c) or 19(d))."
        f.append(f"Action {act!r} is not allowed; allowed: {cls.allowed_actions}.{why}")

    # 3. manoeuvre verification
    sim = None
    ref = reference_inputs(state)
    if act in ("starboard", "port", "reduce_speed", "stop") and ref is not None:
        alter, new_speed = action_params(adv, ref["own_speed"])
        if act in ("starboard", "port") and abs(alter) < 1:
            f.append("alter_course_deg must give the size of the course alteration.")
        if act == "reduce_speed" and new_speed is None:
            f.append("new_speed_kn must give the reduced speed.")
        sim = simulate_manoeuvre(ref["own_course"], ref["own_speed"], ref["target_bearing_true"], ref["target_range_nm"],
                                 ref["target_course"], ref["target_speed"], alter_course_deg=alter,
                                 new_speed_kn=new_speed, safe_cpa_nm=th["safe_cpa_nm"],
                                 min_course_change_deg=th["min_course_change_deg"]).as_dict()
        checks["cpa_safe"] = sim["cpa_meets_safe_distance"]
        if not checks["cpa_safe"]:
            f.append(f"The manoeuvre gives CPA {sim['cpa_nm']:.2f} nm, under the safe {th['safe_cpa_nm']} nm. "
                     "Simulate a larger alteration or a bigger speed reduction.")
        checks["readily_apparent"] = sim["readily_apparent"]
        if not checks["readily_apparent"]:
            f.append(f"The change is too small to be readily apparent (Rule 8(b)); use at least "
                     f"{th['min_course_change_deg']:.0f} deg or halve the speed.")
        if cls.own_role == "give_way" and cls.encounter_type == "crossing" and sim["passes_ahead_of_target"]:
            checks["no_crossing_ahead"] = False
            f.append("Own ship would cross ahead of the other vessel (Rule 15). Choose an action that passes astern.")
        simulated = any(abs(s["alter_course_deg"] - alter) < 1.0 and
                        ((s["new_speed_kn"] is None and new_speed is None) or
                         (s["new_speed_kn"] is not None and new_speed is not None and abs(float(s["new_speed_kn"]) - new_speed) < 0.6))
                        for s in state.simulations)
        checks["simulated_by_agent"] = simulated
        if not simulated:
            f.append("This manoeuvre was not simulated. Call simulate_manoeuvre with exactly these values first.")

    # 4. citation grounding
    cited = [rulebook.parse_citation(c) for c in adv.get("rules_cited") or []]
    cited_nums = {c[0] for c in cited if c}
    ungrounded = sorted(cited_nums - state.retrieved_rules)
    checks["citations_grounded"] = not ungrounded and bool(cited_nums)
    if ungrounded:
        f.append(f"Rules cited but never retrieved with lookup_rule: {ungrounded}. Look them up or remove them.")
    if not cited_nums:
        f.append("Cite the rules relied on (after retrieving them with lookup_rule).")
    main_rule = cls.governing_rules[0]
    checks["main_rule_cited"] = main_rule in cited_nums
    if not checks["main_rule_cited"]:
        f.append(f"The governing rule here is Rule {main_rule}; retrieve and cite it.")

    # 5. wording
    text = adv.get("explanation") or ""
    bad = _FORBIDDEN.search(text)
    checks["advisory_wording"] = bad is None
    if bad:
        f.append(f"Wording {bad.group(0)!r} is not allowed: advise the officer, do not order the helm or call it safe.")

    return Verdict(passed=not f, failures=f, checks=checks, simulation=sim)
