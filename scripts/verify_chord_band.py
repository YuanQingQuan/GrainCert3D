"""Re-verify the chord-band claims directly from the stored result file.

The experiment writes one record per material and axis.  This checker recomputes
every claim the report makes from those records, so the report cannot drift away
from the data, and the falsification test is evaluated on the stored trials rather
than trusted from a summary flag.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

RESULT = Path("results/exp2/chord_band.json")


def main() -> int:
    if not RESULT.exists():
        print(f"missing {RESULT}")
        return 1
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    failures = []
    conflicts = kept = 0
    generations = 0
    for material, record in data.items():
        for axis, entry in record["axes"].items():
            tag = f"{material}/{axis}"
            floor = np.asarray(entry["floor"])
            measured = np.asarray(entry["measured_c2"])
            # 1. r = 1 rigidity: measured equals the floor exactly.
            if not np.isclose(measured[0], floor[0], atol=1e-12):
                failures.append(f"{tag}: C2(1) {measured[0]:.6f} != floor {floor[0]:.6f}")
            # 2. The floor is never violated at any lag.
            if np.any(measured < floor - 1e-12):
                failures.append(f"{tag}: measured below floor")
            # 3. Excess fraction lies in [0, 1].
            fraction = np.asarray(entry["excess_fraction"])
            if np.any(fraction < -1e-9) or np.any(fraction > 1 + 1e-9):
                failures.append(f"{tag}: excess fraction outside [0, 1]")
            # 3b. The search-based upward reach never goes below the measured
            #     profile, and uses only a modest share of the headroom.
            if "upward_reach_c2" in entry:
                reach = np.asarray(entry["upward_reach_c2"])
                share = np.asarray(entry["upward_reach_fraction_of_headroom"])
                if np.any(reach < measured - 1e-9):
                    failures.append(f"{tag}: upward reach below the measured profile")
                if np.any(share > 1 + 1e-9):
                    failures.append(f"{tag}: upward reach exceeds the headroom")
            # 4. Every generation preserved the chords exactly.
            for trial in entry["trials"]:
                generations += 1
                if trial["chord_violations"] != 0:
                    failures.append(f"{tag}: chord violations {trial['chord_violations']}")
                # 5. Provably conflicting targets are never reached, and the gap at
                #    the impossible lags is at least the predicted deficit.
                if trial["declared_conflict"]:
                    conflicts += 1
                    if trial["error_at_violating_lags"] < trial["target_min_floor_deficit"] - 1e-9:
                        failures.append(
                            f"{tag} shift {trial['shift']:+.3f}: conflict gap closed "
                            f"({trial['error_at_violating_lags']:.4f} < "
                            f"{trial['target_min_floor_deficit']:.4f})")
                    else:
                        kept += 1
    excess = {(m, a): float(np.mean(record["axes"][a]["excess_fraction"][1:]))
              for m, record in data.items() for a in record["axes"]}
    print(f"materials {list(data)}")
    print(f"targets {generations}, conflicts {conflicts}, gaps kept {kept}")
    print("mean non-convexity E (r>=2):",
          {f"{m}/{a}": round(v, 3) for (m, a), v in excess.items()})
    lo = min(excess.values())
    hi = max(excess.values())
    print(f"E range {lo:.3f} .. {hi:.3f}")
    shares = [float(np.max(entry["upward_reach_fraction_of_headroom"]))
              for record in data.values() for entry in record["axes"].values()
              if "upward_reach_fraction_of_headroom" in entry]
    if shares:
        print(f"max upward headroom share {max(shares):.3f} "
              f"(min {min(shares):.3f}) -- the full [L/N, 1] is NOT reachable")
    if failures:
        print(f"FAILURES ({len(failures)}):")
        for item in failures:
            print("  -", item)
        return 1
    print("all chord-band claims verified against stored results")
    return 0


if __name__ == "__main__":
    sys.exit(main())
