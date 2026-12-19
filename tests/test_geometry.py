"""Geometry and classification against hand-worked cases.

Each expected value below was worked out by hand (vector triangle) before the
code was run; the comments show the arithmetic.
"""

import math

import pytest

from bridgewatch.colregs import classify
from bridgewatch.config import load_config
from bridgewatch.geometry import encounter_geometry, plot_target, position, simulate_manoeuvre, velocity

TH = load_config().thresholds


def geo(own_c, own_s, brg, rng, tc, ts, heading=None):
    return encounter_geometry(own_c, own_s, heading, brg, rng, tc, ts)


# ---------------------------------------------------------------- geometry

def test_reciprocal_courses_give_zero_cpa():
    # Closing speed 12 + 10 = 22 kn; 6 nm / 22 kn = 16.36 min.
    g = geo(0, 12, 0, 6, 180, 10)
    assert g.cpa_nm == pytest.approx(0, abs=1e-6)
    assert g.tcpa_min == pytest.approx(6 / 22 * 60, rel=1e-6)
    assert g.range_rate_kn == pytest.approx(-22, abs=0.1)
    assert g.aspect == "green 0"


def test_steady_bearing_crossing_collision_course():
    # Target at 045, 6 nm, steering 270 at 12 kn; own 000 at 12 kn.
    # Relative velocity (-12, -12) kn points straight at own ship -> CPA 0,
    # relative speed 12*sqrt(2) = 16.97 kn, TCPA = 6 / 16.97 * 60 = 21.2 min.
    g = geo(0, 12, 45, 6, 270, 12)
    assert g.cpa_nm == pytest.approx(0, abs=1e-6)
    assert g.tcpa_min == pytest.approx(21.21, abs=0.01)
    assert g.bearing_rate_deg_per_min == pytest.approx(0, abs=1e-6)
    assert g.target_side == "starboard"
    # Own ship seen from the target: bearing 225, target heading 270 -> 315 relative = red 45.
    assert g.aspect == "red 45"


def test_offset_passing_cpa_equals_lateral_offset():
    # Target dead ahead but displaced 1 nm to starboard, reciprocal course -> CPA 1 nm.
    brg = math.degrees(math.atan2(1, 5))
    g = geo(0, 10, brg, math.hypot(1, 5), 180, 10)
    assert g.cpa_nm == pytest.approx(1.0, abs=1e-6)
    assert g.tcpa_min == pytest.approx(5 / 20 * 60, rel=1e-6)


def test_opening_target_has_negative_tcpa():
    g = geo(0, 10, 45, 6, 45, 15)
    assert g.tcpa_min < 0 and not g.closing


def test_relative_bearing_uses_heading():
    g = geo(310, 12, 85, 5, 0, 0, heading=310)
    assert g.target_relative_bearing == pytest.approx(135)


def test_plot_target_recovers_course_and_speed():
    # Generate two observations 3 min apart from a known track (270 deg, 12 kn).
    p0 = position(45, 6)
    obs = []
    for t in (0, 3, 6):
        rel = p0 + (velocity(270, 12) - velocity(0, 12)) * t
        brg = math.degrees(math.atan2(rel[0], rel[1])) % 360
        obs.append((t, brg, math.hypot(*rel)))
    r = plot_target(0, 12, obs)
    assert r.target_course == pytest.approx(270, abs=0.01)
    assert r.target_speed == pytest.approx(12, abs=0.01)
    assert r.residual_nm == pytest.approx(0, abs=1e-6)


def test_plot_target_needs_two_observations():
    with pytest.raises(ValueError):
        plot_target(0, 12, [(0, 45, 6)])


def test_starboard_turn_passes_astern_of_crossing_target():
    m = simulate_manoeuvre(0, 12, 45, 6, 270, 12, alter_course_deg=60, safe_cpa_nm=1.0)
    assert m.turn_direction == "starboard"
    assert not m.passes_ahead_of_target
    assert m.cpa_nm > 1.0 and m.cpa_meets_safe_distance
    assert m.readily_apparent


def test_small_turn_is_not_readily_apparent():
    m = simulate_manoeuvre(0, 12, 45, 6, 270, 12, alter_course_deg=10)
    assert not m.readily_apparent
    assert m.cpa_nm < 1.0


def test_port_turn_for_crossing_target_crosses_ahead():
    # Turning away to port in front of a target crossing from starboard: own ship
    # heads 300 and the target, steering 270, catches her up and passes astern of
    # own ship -> own ship has crossed ahead of the target.
    m = simulate_manoeuvre(0, 12, 45, 6, 270, 12, alter_course_deg=-60)
    assert m.turn_direction == "port"
    assert m.passes_ahead_of_target


def test_speed_reduction_is_simulated():
    m = simulate_manoeuvre(0, 12, 45, 6, 270, 12, new_speed_kn=4)
    assert m.speed_change_kn == -8 and m.readily_apparent
    assert m.cpa_nm > 1.0


# ---------------------------------------------------------- classification

def test_head_on():
    c = classify(geo(0, 12, 0, 6, 180, 10), th=TH)
    assert (c.encounter_type, c.own_role, c.doubt) == ("head_on", "both_give_way", False)
    assert c.allowed_actions == ["starboard"]


def test_head_on_doubt_band():
    # Target 8 deg on the starboard bow on a reciprocal course: outside +-6, inside +-10.
    c = classify(geo(0, 12, 8, 6, 188, 10), th=TH)
    assert c.encounter_type == "head_on" and c.doubt


def test_crossing_give_way_and_stand_on():
    give = classify(geo(0, 12, 45, 6, 270, 12), th=TH)
    assert (give.encounter_type, give.own_role) == ("crossing", "give_way")
    assert "port" not in give.allowed_actions
    stand = classify(geo(0, 12, 315, 6, 90, 12), th=TH)
    assert (stand.encounter_type, stand.own_role, stand.stand_on_stage) == ("crossing", "stand_on", "17(a)(i)")
    assert stand.allowed_actions == ["maintain"]


def test_overtaking_both_ways():
    own = classify(geo(0, 15, 0, 2, 0, 8), th=TH)
    assert (own.encounter_type, own.own_role) == ("overtaking", "give_way")
    them = classify(geo(0, 12, 180, 2, 0, 18), th=TH)
    assert (them.encounter_type, them.own_role) == ("being_overtaken", "stand_on")


def test_no_risk_when_opening():
    c = classify(geo(0, 10, 45, 6, 45, 15), th=TH)
    assert (c.risk_of_collision, c.encounter_type) == (False, "no_risk")


def test_rule_18_overrides_crossing_geometry():
    # Fishing vessel on the port bow: geometry says stand-on, Rule 18(a) says give way.
    c = classify(geo(0, 12, 315, 6, 90, 12), target_type="fishing", th=TH)
    assert c.own_role == "give_way" and "18" in c.governing_rules


def test_rule_13_overrides_rule_18():
    c = classify(geo(0, 15, 0, 2, 0, 5), target_type="fishing", th=TH)
    assert c.encounter_type == "overtaking" and c.own_role == "give_way" and "13" in c.governing_rules
    c = classify(geo(0, 8, 180, 2, 0, 12), target_type="sailing", th=TH)
    assert c.encounter_type == "being_overtaken" and c.own_role == "stand_on"


def test_restricted_visibility_forward_of_beam_forbids_port():
    c = classify(geo(0, 12, 315, 6, 90, 12), visibility="restricted", in_sight=False, th=TH)
    assert (c.encounter_type, c.own_role) == ("restricted_visibility", "both_act")
    assert "port" not in c.allowed_actions and "19" in c.governing_rules


def test_restricted_visibility_but_in_sight_uses_section_ii():
    c = classify(geo(0, 12, 315, 6, 90, 12), visibility="restricted", in_sight=True, th=TH)
    assert c.own_role == "stand_on"


def test_stand_on_stages_follow_memory():
    hist = [{"time_min": 0, "bearing_true": 315, "target_course": 90},
            {"time_min": 6, "bearing_true": 315.5, "target_course": 90}]
    g = geo(0, 12, 315.5, 3.2, 90, 12)
    assert classify(g, history=hist, th=TH).stand_on_stage == "17(a)(ii)"
    close = geo(0, 12, 315, 1.6, 90, 12)
    assert classify(close, history=hist, th=TH).stand_on_stage == "17(b)"


def test_overtaking_sector_boundary():
    from bridgewatch.colregs import _in_stern_sector
    # Rule 13(b): "more than 22.5 deg abaft her beam" -> strictly beyond 112.5 deg.
    assert not _in_stern_sector(112.5, 112.5)
    assert _in_stern_sector(112.6, 112.5) and _in_stern_sector(247.4, 112.5)
    assert not _in_stern_sector(247.5, 112.5)
    # The 5 deg doubt band widens the sector to 107.5 deg for Rule 13(c).
    assert _in_stern_sector(110, 112.5 - TH["overtaking_doubt_band_deg"])
