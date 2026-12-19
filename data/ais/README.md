# Real encounters from NOAA AIS data

The "real AIS" evaluation scenarios are built from actual two-ship encounters
recorded by the Automatic Identification System on one day.

## Source

- **Dataset:** NOAA Office for Coastal Management and Bureau of Ocean Energy
  Management, *MarineCadastre.gov Vessel Traffic Data* (AIS), 2023 daily file
  for 15 June 2023. Public domain U.S. Government data.
- **URL:** <https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2023/AIS_2023_06_15.zip>
- **Downloaded:** 2026-11-28. The zip is 328,773,356 bytes and contains one CSV
  of 896 MB with 8,346,960 position reports from 21,116 MMSIs.
- **SHA-256 (zip):** `bb4f228e8935b0d1f6039c0edd01db0c823fb4cc2d7648fa7b4a3be01d85eccb`
- The zip is not committed (`data/ais/raw/` is in `.gitignore`). Download it
  from the URL above to re-run the extraction.

## Study areas

Both areas lie seaward of the COLREGS demarcation lines (33 CFR Part 80), so
the International Rules apply. Neither area contains a traffic separation
scheme, so Rule 10 does not apply.

| Area | Box | Why |
|---|---|---|
| Straits of Florida, off Miami and Fort Lauderdale | 25.2–27.0° N, 80.0–79.2° W | North- and southbound traffic in open water gives head-on, crossing and overtaking cases |
| Gulf of Mexico off Galveston | 27.5–29.0° N, 95.0–93.0° W | Heavy tanker and cargo traffic in the offshore safety fairways |

## Extraction

```bash
python -I data/ais/extract_encounters.py data/ais/raw/AIS_2023_06_15.zip
```

The full screen is in the script's docstring. In short:

- Both ships are Class A, AIS type 60–89 (passenger, cargo or tanker), making
  at least 5 knots, and not reporting a restricted status.
- At some minute, the straight-line prediction gives a CPA under 1 nm with a
  TCPA of 0–30 minutes, at a range of 2–10 nm.
- That first minute is the *report time*. The script then follows both ships
  for 45 minutes and records the closest distance they actually reached and
  each ship's largest change of course and speed.

**Result:** 181 ships in the areas; 127 pairs passed the screen; 125 were kept
after dropping pairs with fewer than 10 tracked minutes or a near-zero
distance. The Gulf has 105 (mostly two-way fairway traffic) and the Straits of
Florida 20. They are in `encounters.csv`.

## Privacy

Ship names, IMO numbers and call signs are never read. MMSIs are replaced by
salted SHA-256 hashes such as `V1A2B3C4D`. The salt is in `data/ais/raw/.salt`,
which git ignores, so the IDs stay the same between runs but cannot be
reversed from the committed files.

## Shortlist for the evaluation

`shortlist.csv` holds 13 encounters chosen for variety in situation and
outcome:

- 4 head-on, including a doubt-band case and one where the ships passed
  starboard to starboard without altering.
- 3 crossings where own ship gives way, including one urgent.
- 3 crossings where own ship stands on, including one where the stand-on ship
  manoeuvred.
- 3 overtaking.

`provisional_situation` is a first sort from the geometry. The real label comes
from the classifier in step 3, and the user reviews it. `what_happened`
records the real ships' actions, which the report compares with the
textbook answer.

## Limits

- AIS COG and SOG are noisy, and heading is sometimes missing. When it is
  missing, the relative bearing falls back to COG.
- The report time comes from an automatic screen, not from what an OOW
  actually saw. Visibility, lights and any VHF agreements between the ships
  are unknown.
- One day in two areas is a small, non-random sample.
