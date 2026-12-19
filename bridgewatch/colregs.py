"""Deterministic COLREGS classification: encounter type, own role, rules, allowed actions.

This is the reference the verifier holds the LLM to. It encodes the
International Rules in the order they take precedence:

1. Restricted visibility and not in sight of one another -> Rule 19 only
   (no stand-on vessel; both take avoiding action).
2. No risk of collision (Rule 7) -> keep monitoring.
3. Overtaking -> Rule 13, which applies "notwithstanding" Rules 14-18.
4. Target with priority under Rule 18 (not under command, restricted in her
   ability to manoeuvre, fishing, sailing, constrained by draft) -> own ship
   keeps out of the way (or avoids impeding).
5. Head-on between power-driven vessels -> Rule 14 (with the 14(c) doubt band).
6. Crossing -> Rule 15 (give-way) or Rule 17 (stand-on, staged by memory).

The numeric bands (head-on +-6 deg, doubt +-10 deg, 112.5 deg sector) are
seamanship conventions or rule-derived values kept in ``config.json``; they are
assumptions, and boundary cases are tested on purpose.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .geometry import Geometry, norm360

PRIORITY_TYPES = {"not_under_command", "restricted_ability", "fishing", "sailing", "constrained_by_draft"}
VESSEL_TYPES = {"power_driven", "unknown"} | PRIORITY_TYPES


@dataclass
class Classification:
    risk_of_collision: bool
    encounter_type: str       # crossing | head_on | overtaking | being_overtaken | restricted_visibility | no_risk
    own_role: str             # give_way | stand_on | both_give_way | both_act | none
    governing_rules: list[str]
    allowed_actions: list[str]  # starboard | port | reduce_speed | stop | maintain
    stand_on_stage: str | None = None   # "17(a)(i)" | "17(a)(ii)" | "17(b)"
    doubt: bool = False
    urgent: bool = False
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def assess_risk(g: Geometry, th: dict) -> tuple[bool, str]:
    if not g.closing or g.tcpa_min <= 0:
        return False, "range opening"
    if g.cpa_nm < th["risk_cpa_nm"] and g.tcpa_min <= th["risk_tcpa_max_min"]:
        return True, f"CPA {g.cpa_nm:.2f} nm under {th['risk_cpa_nm']} nm"
    if g.cpa_nm < th["risk_cpa_nm"]:
        return True, "CPA under the limit but TCPA long: risk deemed to exist, early stage"
    if abs(g.bearing_rate_deg_per_min) < 0.1 and g.range_nm < 6:
        return True, "bearing not appreciably changing (Rule 7(d)(i))"
    return False, f"CPA {g.cpa_nm:.2f} nm at or above {th['risk_cpa_nm']} nm"


def is_urgent(g: Geometry, th: dict) -> bool:
    if not g.closing:
        return False
    return (0 < g.tcpa_min <= th["urgent_tcpa_min"]) or g.range_nm <= th["urgent_range_nm"]


def _in_stern_sector(rel_bearing: float, sector: float) -> bool:
    """True if a relative bearing is more than 22.5 deg abaft the beam."""
    rb = norm360(rel_bearing)
    return sector < rb < 360.0 - sector


def stand_on_stage(g: Geometry, history: list[dict], th: dict) -> tuple[str, list[str]]:
    """Rule 17 stage from the observation history (the 'limited memory' at work)."""
    if is_urgent(g, th):
        return "17(b)", ["so close that the give-way vessel alone cannot avoid collision: stand-on shall act"]
    if len(history) >= 2:
        first, last = history[0], history[-1]
        dt = last["time_min"] - first["time_min"]
        brg_change = abs(((last["bearing_true"] - first["bearing_true"] + 180) % 360) - 180)
        course_change = None
        if first.get("target_course") is not None and last.get("target_course") is not None:
            course_change = abs(((last["target_course"] - first["target_course"] + 180) % 360) - 180)
        if dt >= 3 and brg_change < th["steady_bearing_deg"] and (course_change is None or course_change < th["give_way_no_action_course_deg"]) \
                and g.cpa_nm < th["safe_cpa_nm"]:
            return "17(a)(ii)", [f"bearing changed only {brg_change:.1f} deg in {dt:.0f} min and the give-way vessel has not acted"]
    return "17(a)(i)", ["keep course and speed while the give-way vessel acts"]


def classify(g: Geometry, *, target_type: str = "power_driven", visibility: str = "good",
             in_sight: bool = True, history: list[dict] | None = None, th: dict) -> Classification:
    history = history or []
    risk, why = assess_risk(g, th)
    urgent = risk and is_urgent(g, th)
    sector = th["overtaking_sector_deg"]  # Rule 13(b): more than 22.5 deg abaft the beam = 112.5
    notes = [why]

    # 1. Restricted visibility, not in sight: Rule 19 replaces Section II.
    if visibility == "restricted" and not in_sight:
        if not risk:
            return Classification(False, "no_risk", "none", ["7", "19"], ["maintain"], notes=notes)
        forward = g.target_relative_bearing < 90 or g.target_relative_bearing > 270
        being_overtaken_by_us = _in_stern_sector(g.own_relative_bearing_from_target, sector)
        if forward and not being_overtaken_by_us:
            allowed = ["starboard", "reduce_speed", "stop"]
            notes.append("Rule 19(d)(i): avoid a port turn for a vessel forward of the beam")
        elif forward:
            allowed = ["starboard", "port", "reduce_speed"]
        else:
            # Abeam or abaft: do not turn towards her (Rule 19(d)(ii)).
            allowed = ["port" if g.target_side == "starboard" else "starboard", "maintain"]
            notes.append("Rule 19(d)(ii): avoid turning towards a vessel abeam or abaft the beam")
        return Classification(True, "restricted_visibility", "both_act", ["19", "8", "6"], allowed,
                              urgent=urgent, notes=notes)

    # 2. No risk of collision.
    if not risk:
        return Classification(False, "no_risk", "none", ["7"], ["maintain"], notes=notes)

    # 3. Overtaking (Rule 13 overrides Rules 14-18).
    own_overtaking = _in_stern_sector(g.own_relative_bearing_from_target, sector)
    own_doubt = _in_stern_sector(g.own_relative_bearing_from_target, sector - th["overtaking_doubt_band_deg"])
    if own_overtaking or own_doubt:
        if not own_overtaking:
            notes.append("Rule 13(c): in doubt whether overtaking, so assume overtaking")
        return Classification(True, "overtaking", "give_way", ["13", "16", "8"],
                              ["starboard", "port", "reduce_speed"], doubt=not own_overtaking,
                              urgent=urgent, notes=notes)
    if _in_stern_sector(g.target_relative_bearing, sector):
        stage, why17 = stand_on_stage(g, history, th)
        allowed = {"17(a)(i)": ["maintain"],
                   "17(a)(ii)": ["maintain", "starboard", "reduce_speed"],
                   "17(b)": ["starboard", "port", "reduce_speed", "stop"]}[stage]
        return Classification(True, "being_overtaken", "stand_on", ["13", "17"], allowed,
                              stand_on_stage=stage, urgent=urgent, notes=notes + why17)

    # 4. Rule 18: the target has priority over a power-driven vessel.
    if target_type in PRIORITY_TYPES:
        if target_type == "constrained_by_draft":
            rules, note = ["18", "8"], "Rule 18(d)(i): avoid impeding a vessel constrained by her draft"
        else:
            rules, note = ["18", "16", "8"], f"Rule 18(a): a power-driven vessel keeps out of the way of a {target_type.replace('_', ' ')} vessel"
        allowed = ["starboard", "reduce_speed", "stop"]
        return Classification(True, "crossing" if not _head_on(g, th["head_on_doubt_band_deg"]) else "head_on",
                              "give_way", rules, allowed, urgent=urgent, notes=notes + [note])

    # 5. Head-on (Rule 14), with the doubt band of 14(c).
    if _head_on(g, th["head_on_band_deg"]):
        return Classification(True, "head_on", "both_give_way", ["14", "8"], ["starboard"],
                              urgent=urgent, notes=notes)
    if _head_on(g, th["head_on_doubt_band_deg"]):
        return Classification(True, "head_on", "both_give_way", ["14", "8"], ["starboard"],
                              doubt=True, urgent=urgent,
                              notes=notes + ["Rule 14(c): in doubt whether head-on, so assume it is"])

    # 6. Crossing (Rules 15-17).
    if g.target_relative_bearing <= 180:
        return Classification(True, "crossing", "give_way", ["15", "16", "8"],
                              ["starboard", "reduce_speed", "stop"], urgent=urgent,
                              notes=notes + ["Rule 15: avoid crossing ahead of the other vessel"])
    stage, why17 = stand_on_stage(g, history, th)
    allowed = {"17(a)(i)": ["maintain"],
               "17(a)(ii)": ["maintain", "starboard", "reduce_speed"],
               "17(b)": ["starboard", "reduce_speed", "stop"]}[stage]
    return Classification(True, "crossing", "stand_on", ["15", "17"], allowed,
                          stand_on_stage=stage, urgent=urgent,
                          notes=notes + why17 + ["Rule 17(c): if acting, do not turn to port for a vessel on own port side"])


def _head_on(g: Geometry, band: float) -> bool:
    """Each vessel sees the other ahead or nearly ahead (Rule 14(b))."""
    def near_ahead(rb: float) -> bool:
        return min(norm360(rb), 360 - norm360(rb)) <= band
    return near_ahead(g.target_relative_bearing) and near_ahead(g.own_relative_bearing_from_target)
