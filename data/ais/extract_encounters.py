"""Find real two-ship encounters in one day of NOAA MarineCadastre AIS data.

Input: one daily zip from https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2023/
(Bureau of Ocean Energy Management and NOAA, public domain). Output:
``data/ais/encounters.csv``, one row per candidate encounter, used to build the
"real AIS" evaluation scenarios.

What counts as a candidate encounter
------------------------------------
* Both vessels are Class A AIS, power-driven merchant types (AIS ship type
  60-89: passenger, cargo, tanker), making at least 5 knots, and not reporting a
  restricted status (navigation status 0 "under way using engine" or 15
  "undefined" only).
* Both are inside one of the AREAS below, which lie seaward of the COLREGS
  demarcation lines (33 CFR Part 80), so the International Rules apply.
* At some minute the straight-line prediction from SOG/COG gives
  CPA < ``CPA_MAX_NM`` and 0 < TCPA <= ``TCPA_MAX_MIN``, with the range between
  ``RANGE_MIN_NM`` and ``RANGE_MAX_NM``. The first such minute is the
  "report time": the moment an OOW would first be asked to assess the target.
* Pairs that are effectively in company (relative speed under 2 knots) are
  dropped.

For each encounter the script also records what actually happened afterwards
(closest observed distance, and each ship's largest course and speed change in
the following ``FOLLOW_MIN`` minutes). That is the "real-vs-textbook" evidence:
did the give-way ship act, how early, and by how much.

Privacy: MMSIs are replaced by salted SHA-256 hashes and vessel names, IMO
numbers and call signs are never read. The salt lives in ``data/ais/raw/.salt``
(git-ignored) so the IDs are stable between runs but cannot be reversed from
the committed CSV.

Usage:
    python -I data/ais/extract_encounters.py data/ais/raw/AIS_2023_06_15.zip
"""

from __future__ import annotations

import hashlib
import secrets
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "encounters.csv"
SALT_FILE = HERE / "raw" / ".salt"

EXPECTED_SHA256 = {
    "AIS_2023_06_15.zip": "bb4f228e8935b0d1f6039c0edd01db0c823fb4cc2d7648fa7b4a3be01d85eccb",
}

# name: (lat_min, lat_max, lon_min, lon_max). Both boxes lie offshore of the
# demarcation lines drawn across the harbour entrances.
AREAS = {
    "straits_of_florida": (25.20, 27.00, -80.00, -79.20),
    "gulf_off_galveston": (27.50, 29.00, -95.00, -93.00),
}

MIN_SOG_KN = 5.0
CPA_MAX_NM = 1.0
TCPA_MAX_MIN = 30.0
RANGE_MIN_NM = 2.0
RANGE_MAX_NM = 10.0
MIN_REL_SPEED_KN = 2.0
FOLLOW_MIN = 45

NM_PER_DEG_LAT = 60.0


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_salt() -> str:
    if not SALT_FILE.exists():
        SALT_FILE.write_text(secrets.token_hex(16))
    return SALT_FILE.read_text().strip()


def anon(mmsi: int, salt: str) -> str:
    return "V" + hashlib.sha256(f"{salt}:{mmsi}".encode()).hexdigest()[:8].upper()


def load_tracks(zip_path: Path) -> pd.DataFrame:
    cols = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading",
            "VesselType", "Status", "Length", "Width", "TransceiverClass"]
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        df = pd.read_csv(z.open(name), usecols=cols)

    df = df[(df.TransceiverClass == "A")
            & df.VesselType.between(60, 89)
            & (df.Status.isin([0, 15]) | df.Status.isna())
            & (df.SOG >= MIN_SOG_KN)]

    in_any = np.zeros(len(df), dtype=bool)
    area = np.full(len(df), "", dtype=object)
    for name, (la0, la1, lo0, lo1) in AREAS.items():
        m = df.LAT.between(la0, la1).to_numpy() & df.LON.between(lo0, lo1).to_numpy()
        area[m] = name
        in_any |= m
    df = df[in_any].assign(area=area[in_any])

    df["t"] = pd.to_datetime(df.BaseDateTime).dt.floor("min")
    df["Heading"] = df.Heading.where(df.Heading.between(0, 359.9))
    # One position per ship per minute (the last report in that minute).
    df = df.sort_values("BaseDateTime").groupby(["MMSI", "t"], as_index=False).last()
    return df.drop(columns=["BaseDateTime", "TransceiverClass"])


def velocity_nm_min(sog: np.ndarray, cog: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rad = np.radians(cog)
    return sog * np.sin(rad) / 60.0, sog * np.cos(rad) / 60.0  # east, north


def find_first_reports(df: pd.DataFrame) -> pd.DataFrame:
    """For every minute, test all pairs in the same area; keep each pair's first hit."""
    rows = []
    seen: set[tuple[int, int]] = set()
    for (t, area), g in df.groupby(["t", "area"], sort=True):
        if len(g) < 2:
            continue
        lat0 = np.radians(g.LAT.mean())
        x = (g.LON.to_numpy() * np.cos(lat0)) * NM_PER_DEG_LAT
        y = g.LAT.to_numpy() * NM_PER_DEG_LAT
        vx, vy = velocity_nm_min(g.SOG.to_numpy(), g.COG.to_numpy())
        mmsi = g.MMSI.to_numpy()
        i, j = np.triu_indices(len(g), k=1)
        dx, dy = x[j] - x[i], y[j] - y[i]
        dvx, dvy = vx[j] - vx[i], vy[j] - vy[i]
        rng = np.hypot(dx, dy)
        v2 = dvx ** 2 + dvy ** 2
        rel_speed_kn = np.sqrt(v2) * 60
        with np.errstate(divide="ignore", invalid="ignore"):
            tcpa = np.where(v2 > 0, -(dx * dvx + dy * dvy) / v2, np.inf)
            cpa = np.hypot(dx + dvx * tcpa, dy + dvy * tcpa)
        hit = ((rng >= RANGE_MIN_NM) & (rng <= RANGE_MAX_NM) & (tcpa > 0)
               & (tcpa <= TCPA_MAX_MIN) & (cpa < CPA_MAX_NM) & (rel_speed_kn >= MIN_REL_SPEED_KN))
        for k in np.flatnonzero(hit):
            a, b = sorted((int(mmsi[i[k]]), int(mmsi[j[k]])))
            if (a, b) in seen:
                continue
            seen.add((a, b))
            rows.append({"t": t, "area": area, "mmsi_a": a, "mmsi_b": b,
                         "range_nm": rng[k], "cpa_nm": cpa[k], "tcpa_min": tcpa[k]})
    return pd.DataFrame(rows)


def ang_diff(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def follow_up(df: pd.DataFrame, rep: pd.Series) -> dict | None:
    """What happened in the FOLLOW_MIN minutes after the report time."""
    t0, t1 = rep.t, rep.t + pd.Timedelta(minutes=FOLLOW_MIN)
    a = df[(df.MMSI == rep.mmsi_a) & df.t.between(t0, t1)].set_index("t")
    b = df[(df.MMSI == rep.mmsi_b) & df.t.between(t0, t1)].set_index("t")
    both = a.join(b, suffixes=("_a", "_b"), how="inner")
    if len(both) < 10 or t0 not in both.index:
        return None
    lat0 = np.radians(both.LAT_a.mean())
    d = np.hypot((both.LON_b - both.LON_a) * np.cos(lat0) * NM_PER_DEG_LAT,
                 (both.LAT_b - both.LAT_a) * NM_PER_DEG_LAT)
    first = both.loc[t0]
    return {
        "observed_min_dist_nm": float(d.min()),
        "observed_min_dist_after_min": float((d.idxmin() - t0).total_seconds() / 60),
        "a_max_course_change_deg": float(np.max(np.abs(ang_diff(both.COG_a, first.COG_a)))),
        "b_max_course_change_deg": float(np.max(np.abs(ang_diff(both.COG_b, first.COG_b)))),
        "a_max_speed_change_kn": float(np.max(np.abs(both.SOG_a - first.SOG_a))),
        "b_max_speed_change_kn": float(np.max(np.abs(both.SOG_b - first.SOG_b))),
        "minutes_tracked": int(len(both)),
    }


def snapshot(df: pd.DataFrame, mmsi: int, t: pd.Timestamp) -> pd.Series:
    return df[(df.MMSI == mmsi) & (df.t == t)].iloc[0]


def true_bearing(lat1, lon1, lat2, lon2) -> float:
    lat0 = np.radians((lat1 + lat2) / 2)
    dx = (lon2 - lon1) * np.cos(lat0)
    dy = lat2 - lat1
    return float(np.degrees(np.arctan2(dx, dy)) % 360)


def main(zip_arg: str) -> int:
    zip_path = Path(zip_arg)
    expected = EXPECTED_SHA256.get(zip_path.name)
    digest = file_sha256(zip_path)
    if expected and digest != expected:
        print(f"SHA-256 mismatch for {zip_path.name}: {digest}", file=sys.stderr)
        return 1

    salt = load_salt()
    df = load_tracks(zip_path)
    print(f"{len(df):,} ship-minutes, {df.MMSI.nunique()} ships in the study areas")

    reports = find_first_reports(df)
    print(f"{len(reports)} pairs met the CPA/TCPA screen")

    out = []
    for _, rep in reports.iterrows():
        fu = follow_up(df, rep)
        if fu is None or fu["observed_min_dist_nm"] < 0.02:
            continue  # too short a track, or a duplicate / rafted pair
        a, b = snapshot(df, rep.mmsi_a, rep.t), snapshot(df, rep.mmsi_b, rep.t)
        brg_ab = true_bearing(a.LAT, a.LON, b.LAT, b.LON)
        out.append({
            "encounter_id": f"AIS-{rep.t:%Y%m%d}-{anon(rep.mmsi_a, salt)}-{anon(rep.mmsi_b, salt)}",
            "area": rep.area,
            "report_time_utc": f"{rep.t:%Y-%m-%dT%H:%MZ}",
            "a_id": anon(rep.mmsi_a, salt), "b_id": anon(rep.mmsi_b, salt),
            "a_lat": a.LAT, "a_lon": a.LON, "a_sog_kn": a.SOG, "a_cog_deg": a.COG, "a_heading_deg": a.Heading,
            "a_type": int(a.VesselType), "a_length_m": a.Length,
            "b_lat": b.LAT, "b_lon": b.LON, "b_sog_kn": b.SOG, "b_cog_deg": b.COG, "b_heading_deg": b.Heading,
            "b_type": int(b.VesselType), "b_length_m": b.Length,
            "range_nm": round(rep.range_nm, 2),
            "true_bearing_a_to_b_deg": round(brg_ab, 1),
            "rel_bearing_from_a_deg": round(float((brg_ab - (a.Heading if pd.notna(a.Heading) else a.COG)) % 360), 1),
            "course_diff_deg": round(float(abs(ang_diff(b.COG, a.COG))), 1),
            "predicted_cpa_nm": round(rep.cpa_nm, 2),
            "predicted_tcpa_min": round(rep.tcpa_min, 1),
            **{k: round(v, 2) if isinstance(v, float) else v for k, v in fu.items()},
        })

    res = pd.DataFrame(out).sort_values(["area", "report_time_utc"])
    res.to_csv(OUT, index=False)
    print(f"Wrote {len(res)} encounters to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(HERE / "raw" / "AIS_2023_06_15.zip")))
