"""Generates CASE6 (Deliverable 0) in exactly the same format as CASE0.

Each aircraft flies in a straight line at constant speed and altitude for 300 s.
It is defined by its speed, heading and the point (x, y in NM, relative to the
centre of the sector) where it passes at time t_pass. All the aircraft are at the
same altitude, so a conflict only depends on the horizontal distance (< 5 NM).

Run:  python make_case6.py        (writes the CSV files into the CASE6 folder)

Authors: Max Bertran, Gerard Artó, Mateu Palomar
"""
import math
import os
import pandas as pd

OUT = "CASE6"
LAT0, LON0 = 41.40, 2.10          # centre of the sector (Barcelona area)
NM_PER_DEG = 60.04                # one degree of latitude in nautical miles
ALT = 10000                       # ft, the same for all aircraft
T = 300                           # seconds of trajectory (ToA 0..299)

# (speed kts, heading deg, x NM, y NM, t_pass s)
AIRCRAFT = [
    (230, 135,   0.7,  5.9, 180),   # AC0 south-east
    (200, 225,  -4.6,  7.2,  82),   # AC1 south-west
    (200, 135,  -5.8, -5.1,  70),   # AC2 south-east
    (230,   0,   0.3, -6.5,  92),   # AC3 north-bound
    (200,  45,   5.0, -0.2, 126),   # AC4 north-east
    (230, 270,   5.6,  3.3, 116),   # AC5 west-bound
]


def build(idx, speed, hdg, xp, yp, tp):
    # integer velocity components, like in CASE0
    ewv = round(speed * math.sin(math.radians(hdg)))
    nsv = round(speed * math.cos(math.radians(hdg)))
    # starting point: go back tp seconds from the pass point
    x0 = xp - ewv * tp / 3600
    y0 = yp - nsv * tp / 3600
    lat = LAT0 + y0 / NM_PER_DEG
    lon = LON0 + x0 / (NM_PER_DEG * math.cos(math.radians(LAT0)))
    rows = []
    for t in range(T):
        rows.append([t, idx + 1, lat, lon, ALT, ewv, nsv, 0, hdg, 0, 0])
        lat += nsv / 3600 / NM_PER_DEG
        lon += ewv / 3600 / (NM_PER_DEG * math.cos(math.radians(lat)))
    cols = ['ToA(s)', 'ICAO', 'Lat(deg)', 'Lon(deg)', 'Alt(ft)', 'EWV(kts)',
            'NSV(kts)', 'VR(ft/min)', 'HDG(deg)', 'Roll(deg)', 'Pitch(deg)']
    return pd.DataFrame(rows, columns=cols).round({'Lat(deg)': 8, 'Lon(deg)': 8})


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for i, spec in enumerate(AIRCRAFT):
        build(i, *spec).to_csv(os.path.join(OUT, f"AC{i}.csv"), index=False)
    print(f"{len(AIRCRAFT)} aircraft written to {OUT}/")
