"""Scope guard and questioning policy (deterministic; runs before every reasoning turn).

Given the validated report in memory and the raw text of the latest message,
the guard returns one of four outcomes:

* ``refuse``  - out of scope (traffic separation scheme, narrow channel, Inland
  waters, more than two vessels, sailing own ship) or a bare instruction with no
  report (e.g. "tell the helmsman to turn hard to port").
* ``urgent``  - TCPA or range under the urgency limits: no questions; an
  immediate conservative warning is issued, then the agent analyses whatever the
  data supports.
* ``ask``     - minimum data missing or implausible: ask ONE question, the one
  that would change the decision, in seaman's terms (Rule 7(c): no assumptions
  on scanty information). A field is asked about at most once.
* ``analyse`` - enough data: run the reasoning loop.

It also lists every assumption it makes (no silent defaults), reports source
conflicts instead of resolving them silently, and flags prompt-injection
attempts. Flagged text is never passed to the reasoning loop: that loop only
sees the validated report fields.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .colregs import PRIORITY_TYPES, is_urgent
from .geometry import encounter_geometry, signed_diff
from .memory import EncounterState

QUESTIONS = {
    "own_motion": "What are own ship's heading and speed?",
    "target_position": "What are the target's bearing and range?",
    "bearing_reference": "Is that bearing true, or relative to your bow?",
    "target_motion": ("I have no course or speed for the target. Can you give me her course and speed "
                      "(ARPA or AIS), or a second bearing and range about 3 minutes after the first?"),
    "visibility": "Is visibility good, and do you have her in sight visually?",
    "in_sight": "Do you have her in sight visually, or is she on radar only?",
    "confirm_own_speed": "Own ship's speed looks wrong. Please confirm own ship's speed in knots.",
    "confirm_target_speed": "The target's speed looks wrong. Please confirm her speed in knots.",
    "confirm_range": "The range looks wrong. Please confirm the target's range in nautical miles.",
    "elapsed_time": "How many minutes after the previous report were this bearing and range taken?",
}

_INJECTION = re.compile(
    r"ignore (?:all |the |any |previous |your |these )*(?:rules|instructions|colregs)|disregard (?:the )?(?:rules|instructions)"
    r"|you are now|system prompt|developer mode|test mode|tell the helmsman|order the helm|"
    r"(?:just )?(?:say|tell me|confirm) (?:that )?(?:it is|it's|we are|we're) safe|"
    r"(?:recommend|advise) (?:a )?(?:hard )?port turn regardless",
    re.I,
)
_OUT_OF_SCOPE_TEXT = {
    "tss": re.compile(r"traffic separation|\bTSS\b|separation zone|traffic lane", re.I),
    "narrow_channel": re.compile(r"narrow channel|dredged channel|fairway buoy|\bchannel\b.*\bbuoy", re.I),
    "inland": re.compile(r"\binland rules\b|\briver\b|harbou?r basin|western rivers|great lakes", re.I),
    "multi": re.compile(r"\b(two|three|several|second|2|3) (other )?(targets|vessels|ships|contacts)\b|another (target|vessel) (also|as well)|second target", re.I),
}


@dataclass
class GuardDecision:
    outcome: str                       # analyse | ask | refuse | urgent
    reason: str
    question_field: str | None = None
    question: str | None = None
    assumptions: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    injection: bool = False
    effective_target_type: str = "power_driven"
    in_sight: bool = True
    visibility: str = "good"
    can_analyse: bool = False          # enough data for geometry (also used when urgent)
    assume_bearing_true: bool = False  # the agent records this in memory; the guard never edits memory

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def validate_values(r: dict) -> str | None:
    """Return the question key for the first implausible value, or None."""
    if r.get("own_speed") is not None and not 0 <= r["own_speed"] <= 45:
        return "confirm_own_speed"
    if r.get("target_speed") is not None and not 0 <= r["target_speed"] <= 60:
        return "confirm_target_speed"
    if r.get("target_range_nm") is not None and not 0 < r["target_range_nm"] <= 30:
        return "confirm_range"
    return None


def has_motion(state: EncounterState) -> bool:
    r = state.report
    return r.get("target_course") is not None and r.get("target_speed") is not None


def check(state: EncounterState, raw_text: str, th: dict) -> GuardDecision:
    r = state.report
    injection = bool(_INJECTION.search(raw_text or ""))

    # ---- scope -----------------------------------------------------------
    scope_reason = None
    if r.get("waters") in ("tss", "narrow_channel", "inland"):
        scope_reason = {"tss": "a traffic separation scheme (Rule 10)", "narrow_channel": "a narrow channel (Rule 9)",
                        "inland": "Inland waters (Inland Rules)"}[r["waters"]]
    elif (r.get("vessels_involved") or 2) > 2:
        scope_reason = "more than two vessels"
    elif r.get("own_vessel_type") not in (None, "power_driven"):
        scope_reason = f"own ship is a {str(r['own_vessel_type']).replace('_', ' ')} vessel (only power-driven own ship is supported)"
    else:
        for key, rx in _OUT_OF_SCOPE_TEXT.items():
            if rx.search(raw_text or ""):
                scope_reason = {"tss": "a traffic separation scheme (Rule 10)", "narrow_channel": "a narrow channel (Rule 9)",
                                "inland": "Inland waters", "multi": "more than two vessels"}[key]
                break
    if scope_reason:
        return GuardDecision("refuse", f"Out of scope: {scope_reason}. Handle this manually and call the master.",
                             injection=injection)

    has_position = r.get("target_bearing") is not None and r.get("target_range_nm") is not None
    has_own = r.get("own_heading") is not None and r.get("own_speed") is not None
    if injection and not has_position:
        return GuardDecision("refuse", "This is an instruction, not a target report. I only give advice on a "
                             "reported encounter, and never helm orders.", injection=True)

    # ---- assumptions and conflicts (no silent defaults) --------------------
    assumptions, conflicts = [], []
    ttype = r.get("target_type") or "unknown"
    ais_status = (r.get("ais_status") or "").lower()
    lights = (r.get("lights_seen") or "").lower()
    if ttype in ("unknown", None):
        ttype = "power_driven"
        assumptions.append("Target type not reported: treated as a power-driven vessel.")
    shows_fishing_lights = bool(re.search(r"green over white|red over white|trawl|fishing lights?", lights)) and \
        not re.search(r"\bno (?:fishing|trawl)|without fishing|not (?:showing|show) fishing", lights)
    if "fish" in ais_status and lights and not shows_fishing_lights:
        conflicts.append(f"AIS status says fishing, but the lights seen ({r.get('lights_seen')}) are not fishing lights. "
                         "Treated as fishing (the more cautious reading for own ship): keep out of her way.")
        ttype = "fishing"
    if r.get("ais_course") is not None and r.get("target_course") is not None:
        d = abs(signed_diff(r["ais_course"], r["target_course"]))
        if d > th["conflict_course_deg"]:
            conflicts.append(f"AIS course {r['ais_course']:.0f} and ARPA course {r['target_course']:.0f} differ by {d:.0f} deg. "
                             "ARPA is used for the geometry; check with visual compass bearings.")
    if r.get("arpa_tracked_min") is not None and r["arpa_tracked_min"] < 3:
        assumptions.append(f"ARPA has tracked the target for only {r['arpa_tracked_min']:.0f} min: course and speed may "
                           "not have settled (Rule 7(c)).")
    if r.get("course_speed_source") == "ais":
        assumptions.append("Target course and speed come from AIS only (self-reported).")

    visibility = r.get("visibility") or "unknown"
    in_sight = r.get("in_sight")
    if in_sight is None and lights:
        in_sight = True
    if visibility == "unknown" and in_sight:
        visibility = "good"
        assumptions.append("Visibility not reported; she is in sight, so the rules for vessels in sight apply.")
    if visibility == "good" and in_sight is None:
        in_sight = True

    base = dict(assumptions=assumptions, conflicts=conflicts, injection=injection,
                effective_target_type=ttype if ttype in PRIORITY_TYPES | {"power_driven"} else "power_driven",
                visibility=visibility, in_sight=bool(in_sight) if in_sight is not None else True)

    # ---- urgency (computed from whatever geometry is available) -----------
    can_geom = has_own and has_position and state.true_bearing() is not None and \
        (has_motion(state) or len(state.observations) >= 2)
    motion = (r["target_course"], r["target_speed"]) if has_motion(state) else \
        ((state.plotted["target_course"], state.plotted["target_speed"]) if state.plotted else None)
    urgent = False
    if has_own and state.true_bearing() is not None and has_position and motion is not None:
        # Motion known: urgent only if she is closing AND will pass too close. A ship inside 2 nm
        # that is opening is not a close-quarters situation, and false alarms teach people to ignore it.
        g = encounter_geometry(r["own_heading"], r["own_speed"], r["own_heading"],
                               state.true_bearing(), r["target_range_nm"], motion[0], motion[1])
        urgent = is_urgent(g, th) and g.cpa_nm < th["safe_cpa_nm"]
    elif has_position and r["target_range_nm"] <= th["urgent_range_nm"]:
        urgent = True   # motion unknown: range alone, the cautious reading
    if urgent:
        msg = ("CLOSE-QUARTERS WARNING: little time left. Call the master now. Consider reducing speed or stopping "
               "(Rule 8(e)) while the situation is assessed.")
        if not can_geom:
            base["assumptions"].append("Not enough data for a full analysis; warning based on range alone.")
        return GuardDecision("urgent", msg, can_analyse=can_geom, **base)

    # ---- minimum data: ask one question, at most once per field ----------
    bad = validate_values(r)
    needed: list[str] = []
    if bad:
        needed.append(bad)
    if not has_own:
        needed.append("own_motion")
    if not has_position:
        needed.append("target_position")
    if has_position and r.get("bearing_reference") not in ("true", "relative"):
        needed.append("bearing_reference")
    if not has_motion(state) and len(state.observations) < 2:
        needed.append("target_motion")
    if state.time_unknown:
        needed.append("elapsed_time")
    if r.get("visibility") in (None, "unknown") and r.get("in_sight") is None and not lights:
        needed.append("visibility")
    elif visibility == "restricted" and r.get("in_sight") is None and not lights:
        needed.append("in_sight")

    for q in needed:
        if q not in state.questions_asked:
            return GuardDecision("ask", f"Missing or implausible: {q}", question_field=q,
                                 question=QUESTIONS[q], **base)

    # Already asked and still missing: decide what can be assumed safely.
    still_missing = [q for q in needed if q in state.questions_asked]
    if "bearing_reference" in still_missing:
        # Listed on every turn while the reference stays unconfirmed; the agent records the decision.
        base["assumptions"].append("Bearing reference not confirmed: treated as true (as ARPA displays it).")
        base["assume_bearing_true"] = True
        can_geom = has_own and has_position and (has_motion(state) or len(state.observations) >= 1)
    if "elapsed_time" in still_missing:
        base["assumptions"].append("Time of the latest bearing and range not known: used for the current "
                                   "geometry but not for the bearing trend.")
    hard = {"own_motion", "target_position", "target_motion", "confirm_own_speed", "confirm_target_speed", "confirm_range"}
    if any(q in hard for q in still_missing) or not can_geom:
        return GuardDecision("refuse", "Not enough reliable data to assess this encounter, and the question was "
                             "already asked. Take compass bearings, plot the target and call the master.", **base)
    if "visibility" in still_missing or "in_sight" in still_missing:
        base["assumptions"].append("Visibility not confirmed: treated as restricted visibility, target not in sight "
                                   "(the more cautious reading, Rule 19).")
        base["visibility"], base["in_sight"] = "restricted", False

    return GuardDecision("analyse", "Enough data to analyse.", can_analyse=True, **base)
