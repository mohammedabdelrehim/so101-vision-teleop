"""Summarise a hand_teleop_node --log CSV, per test phase and arm.

For each single-axis phase, shows how much every intent channel moved (robust range,
5th-95th percentile) and the jitter (median frame-to-frame change). In a clean mapping the
phase's own channel dominates and the others stay near zero (cross-talk).

  python block1_bridge/analyze_log.py run.csv
"""
import sys

import numpy as np
import pandas as pd

EXPECT = {"1": "i_pan", "2": "i_height", "3": "i_reach", "4": "i_pitch", "5": "i_roll", "6": "i_grip"}
NAMES = {"0": "free", "1": "left-right", "2": "up-down", "3": "toward-away", "4": "pitch", "5": "roll", "6": "grip"}
CH = [("i_pan", "deg", 57.2958), ("i_reach", "cm", 100), ("i_height", "cm", 100),
      ("i_pitch", "deg", 57.2958), ("i_roll", "deg", 57.2958), ("i_grip", "%", 100)]
RAW = [("x", "img"), ("y", "img"), ("size", "img"), ("pitch", "rad"), ("roll", "rad"), ("grip_deg", "deg")]


def rng(v):
    return float(np.percentile(v, 95) - np.percentile(v, 5)) if len(v) > 5 else float("nan")


def main(path):
    df = pd.read_csv(path, dtype={"phase": str})
    df = df[df["mode"] == "TRACK"]
    for (arm, ph), g in df.groupby(["arm", "phase"], sort=True):
        if len(g) < 10:
            continue
        print(f"\n== {arm} phase {ph} ({NAMES.get(ph, '?')}): {len(g)} frames, {g.t.iloc[-1] - g.t.iloc[0]:.1f} s, "
              f"conf {g.conf.median():.2f}")
        print("  raw range : " + "  ".join(f"{c}={rng(g[c].values):.3f}" for c, _ in RAW))
        want = EXPECT.get(ph)
        main_r = rng(g[want].values) if want else None
        for c, unit, k in CH:
            r = rng(g[c].values) * k
            jit = float(np.median(np.abs(np.diff(g[c].values)))) * k
            tag = ""
            if want:
                tag = "  <- intended" if c == want else (f"  cross-talk {rng(g[c].values) / main_r * 100:4.0f}% of intended"
                                                         if main_r and c[2:] in ("pan", "reach", "height") and want[2:] in ("pan", "reach", "height") else "")
            print(f"  {c[2:]:7s} range {r:7.1f} {unit:3s}  jitter {jit:5.2f} {unit}/frame{tag}")


if __name__ == "__main__":
    main(sys.argv[1])
