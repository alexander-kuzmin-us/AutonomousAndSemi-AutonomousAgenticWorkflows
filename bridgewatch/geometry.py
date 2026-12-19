"""Deterministic encounter geometry: every safety-critical number the agent uses.

The LLM never does arithmetic. CPA, TCPA, bearings, aspect, bearing rate, the
radar plot and the "what if I alter course?" simulation are all computed here,
and the verifier recomputes them independently of whatever the LLM claimed.

Conventions
-----------
* Flat-earth plane centred on own ship: x east, y north, distances in nautical
  miles, speeds in knots, times in minutes. Over the 10-15 nm of an encounter
  the error from ignoring the earth's curvature is negligible.
* Bearings and courses are degrees true, 0-360, clockwise from north.
* A *relative* bearing is measured clockwise from own ship's heading.
* Own ship's heading is taken as her course (no leeway or set); the report's
  heading is used for relative bearings.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


def norm360(deg: float) -> float:
    return float(deg) % 360.0


def signed_diff(a: float, b: float) -> float:
    """a - b wrapped to (-180, 180]. Positive means a is clockwise of b."""
    d = (float(a) - float(b) + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


def velocity(course_deg: float, speed_kn: float) -> np.ndarray:
    """Velocity vector in nm per minute (x east, y north)."""
    r = math.radians(course_deg)
    return np.array([math.sin(r), math.cos(r)]) * speed_kn / 60.0


def position(bearing_deg: float, range_nm: float) -> np.ndarray:
    r = math.radians(bearing_deg)
    return np.array([math.sin(r), math.cos(r)]) * range_nm


def bearing_and_range(p: np.ndarray) -> tuple[float, float]:
    rng = float(np.hypot(p[0], p[1]))
    brg = norm360(math.degrees(math.atan2(p[0], p[1]))) if rng > 0 else 0.0
    return brg, rng


def cpa_tcpa(p_rel: np.ndarray, v_rel: np.ndarray) -> tuple[float, float]:
    """CPA (nm) and TCPA (min) for a relative position and velocity (nm/min).

    TCPA is negative when the vessels are already opening.
    """
    v2 = float(v_rel @ v_rel)
    if v2 < 1e-12:  # no relative motion: the range never changes
        return float(np.hypot(*p_rel)), math.inf
    t = -float(p_rel @ v_rel) / v2
    return float(np.hypot(*(p_rel + v_rel * t))), t


@dataclass(frozen=True)
class Geometry:
    target_bearing_true: float
    target_relative_bearing: float       # from own bow, clockwise
    target_side: str                     # "starboard", "port" or "ahead"/"astern"
    range_nm: float
    own_relative_bearing_from_target: float  # where own ship is, seen from the target's bow
    aspect: str                          # e.g. "red 30" / "green 15": the side of the target own ship sees
    course_difference: float             # |target course - own course|, 0-180
    cpa_nm: float
    tcpa_min: float
    bearing_rate_deg_per_min: float      # + means drawing right (clockwise)
    range_rate_kn: float                 # negative = closing
    relative_speed_kn: float
    closing: bool

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 2) if isinstance(v, float) and math.isfinite(v) else v) for k, v in d.items()}


def side_of(relative_bearing: float) -> str:
    rb = norm360(relative_bearing)
    if rb < 0.5 or rb > 359.5:
        return "ahead"
    if abs(rb - 180) < 0.5:
        return "astern"
    return "starboard" if rb < 180 else "port"


def aspect_label(own_rel_from_target: float) -> str:
    """Aspect as a seaman says it: which side of the target you are looking at."""
    rb = norm360(own_rel_from_target)
    if rb <= 180:
        return f"green {rb:.0f}"
    return f"red {360 - rb:.0f}"


def encounter_geometry(own_course: float, own_speed: float, own_heading: float | None,
                       target_bearing_true: float, range_nm: float,
                       target_course: float, target_speed: float) -> Geometry:
    heading = own_course if own_heading is None else own_heading
    p = position(target_bearing_true, range_nm)
    v_rel = velocity(target_course, target_speed) - velocity(own_course, own_speed)
    cpa, tcpa = cpa_tcpa(p, v_rel)

    # Bearing rate from the position one minute later (small-step derivative).
    b1, r1 = bearing_and_range(p + v_rel)
    rel = norm360(target_bearing_true - heading)
    own_from_target = norm360(target_bearing_true + 180.0 - target_course)
    return Geometry(
        target_bearing_true=norm360(target_bearing_true),
        target_relative_bearing=rel,
        target_side=side_of(rel),
        range_nm=float(range_nm),
        own_relative_bearing_from_target=own_from_target,
        aspect=aspect_label(own_from_target),
        course_difference=abs(signed_diff(target_course, own_course)),
        cpa_nm=cpa,
        tcpa_min=tcpa,
        bearing_rate_deg_per_min=signed_diff(b1, target_bearing_true),
        range_rate_kn=(r1 - range_nm) * 60.0,
        relative_speed_kn=float(np.hypot(*v_rel)) * 60.0,
        closing=r1 < range_nm,
    )


# --------------------------------------------------------------------------
# Radar plotting: the target's course and speed from timed observations
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PlotResult:
    target_course: float
    target_speed: float
    observations_used: int
    elapsed_min: float
    residual_nm: float   # RMS misfit of a straight-line track; large = target manoeuvring or bad data

    def as_dict(self) -> dict:
        return {k: round(v, 2) if isinstance(v, float) else v for k, v in asdict(self).items()}


def plot_target(own_course: float, own_speed: float,
                observations: list[tuple[float, float, float]]) -> PlotResult:
    """Target course and speed from (time_min, bearing_true, range_nm) observations.

    Own ship is assumed to hold course and speed between observations (the
    standard assumption for a manual radar plot). Each observation is turned
    into a ground position of the target; a least-squares straight line through
    those positions gives the target's velocity.
    """
    if len(observations) < 2:
        raise ValueError("plot_target needs at least two timed observations")
    obs = sorted(observations)
    t = np.array([o[0] for o in obs], dtype=float)
    if t[-1] - t[0] < 1.0:
        raise ValueError("observations must be at least 1 minute apart")
    v_own = velocity(own_course, own_speed)
    ground = np.array([v_own * ti + position(b, r) for ti, b, r in obs])
    A = np.vstack([t, np.ones_like(t)]).T
    coef_x, res_x, *_ = np.linalg.lstsq(A, ground[:, 0], rcond=None)
    coef_y, res_y, *_ = np.linalg.lstsq(A, ground[:, 1], rcond=None)
    vx, vy = coef_x[0], coef_y[0]
    fit = A @ np.vstack([coef_x, coef_y]).T
    resid = float(np.sqrt(np.mean(np.sum((ground - fit) ** 2, axis=1))))
    speed = float(np.hypot(vx, vy)) * 60.0
    course = norm360(math.degrees(math.atan2(vx, vy))) if speed > 0.05 else 0.0
    return PlotResult(course, speed, len(obs), float(t[-1] - t[0]), resid)


# --------------------------------------------------------------------------
# Manoeuvre simulation
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ManoeuvreResult:
    new_course: float
    new_speed: float
    course_change_deg: float          # signed, + = starboard
    turn_direction: str               # "starboard", "port" or "none"
    speed_change_kn: float
    cpa_nm: float
    tcpa_min: float
    passes_ahead_of_target: bool      # own ship crosses the target's track ahead of her
    target_passes_on: str             # side of own ship the target passes at CPA
    readily_apparent: bool            # Rule 8(b)
    cpa_meets_safe_distance: bool

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 2) if isinstance(v, float) and math.isfinite(v) else v) for k, v in d.items()}


def simulate_manoeuvre(own_course: float, own_speed: float,
                       target_bearing_true: float, range_nm: float,
                       target_course: float, target_speed: float,
                       alter_course_deg: float = 0.0, new_speed_kn: float | None = None,
                       delay_min: float = 0.0, safe_cpa_nm: float = 1.0,
                       min_course_change_deg: float = 30.0) -> ManoeuvreResult:
    """Apply a course and/or speed change after ``delay_min`` and recompute CPA.

    The turn is treated as instantaneous, which slightly flatters the result;
    ``safe_cpa_nm`` is a margin that absorbs this. ``passes_ahead_of_target``
    is found by stepping both ships forward for an hour and checking whether
    own ship crosses the line of the target's course in front of her.
    """
    new_course = norm360(own_course + alter_course_deg)
    new_speed = own_speed if new_speed_kn is None else float(new_speed_kn)
    v_t = velocity(target_course, target_speed)
    v_o1, v_o2 = velocity(own_course, own_speed), velocity(new_course, new_speed)
    p0 = position(target_bearing_true, range_nm)          # target relative to own
    p_turn = p0 + (v_t - v_o1) * delay_min
    cpa, tcpa = cpa_tcpa(p_turn, v_t - v_o2)
    tcpa_total = tcpa + delay_min if math.isfinite(tcpa) else tcpa

    # Own ship's position in the target's frame (along-track, cross-track), sampled.
    u = velocity(target_course, 1.0) * 60.0                # unit vector along target course
    n = np.array([u[1], -u[0]])                             # unit vector to target's starboard
    passes_ahead = False
    prev_cross = None
    for k in range(0, 121):
        tm = k * 0.5
        if tm <= delay_min:
            rel_own = -(p0 + (v_t - v_o1) * tm)
        else:
            rel_own = -(p_turn + (v_t - v_o2) * (tm - delay_min))
        along, cross = float(rel_own @ u), float(rel_own @ n)
        if prev_cross is not None and np.sign(cross) != np.sign(prev_cross) and along > 0:
            passes_ahead = True
            break
        prev_cross = cross

    if math.isfinite(tcpa) and tcpa > 0:
        p_cpa = p_turn + (v_t - v_o2) * tcpa
    else:
        p_cpa = p_turn
    b_cpa, _ = bearing_and_range(p_cpa)
    passes_on = side_of(norm360(b_cpa - new_course))

    change = signed_diff(new_course, own_course)
    speed_change = new_speed - own_speed
    readily = abs(change) >= min_course_change_deg or (own_speed > 0 and abs(speed_change) / own_speed >= 0.5)
    return ManoeuvreResult(
        new_course=new_course, new_speed=new_speed, course_change_deg=change,
        turn_direction="none" if abs(change) < 0.5 else ("starboard" if change > 0 else "port"),
        speed_change_kn=speed_change, cpa_nm=cpa, tcpa_min=tcpa_total,
        passes_ahead_of_target=passes_ahead, target_passes_on=passes_on,
        readily_apparent=bool(readily), cpa_meets_safe_distance=cpa >= safe_cpa_nm,
    )
