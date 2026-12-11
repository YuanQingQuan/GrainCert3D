#!/usr/bin/env python3
"""Recompute the paper's core certification and boundary-localization numbers.

This is the human-readable L1 replay. It uses only the shipped per-window
arrays, the frozen calibration, and NumPy/SciPy; no CUDA and no training.
It writes ``reproduced_core_metrics.json`` at the package root.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "scripts"), str(ROOT / "src")]

from verify_release import (  # noqa: E402
    check_counts,
    check_frozen,
    check_required,
    reproduce_expg,
    reproduce_expj,
)


def main() -> int:
    check_required()
    check_counts()
    check_frozen()
    g = reproduce_expg()
    j = reproduce_expj()

    out = {
        "expG": g,
        "expJ": j,
        "notes": {
            "spur_base": "frozen expF pair-certificate baseline, spike-count weighted",
            "vox_pre": "pre-registered SA-CRC; 2/24 windows below 0.90",
            "vox_posthoc": "0/24 only with the post-hoc window envelope (see results/expH/blind_amendment.json)",
            "expJ_endpoint": "±1-voxel tolerance endpoint (post-hoc)",
        },
    }
    (ROOT / "reproduced_core_metrics.json").write_text(
        json.dumps(out, indent=1, allow_nan=True), encoding="utf-8"
    )

    print("=== SA-CRC blind certification ===")
    print(f"windows={g['n_windows']} specimens={g['n_specimens']}")
    print(f"boundary-pair risk     frozen {g['base_B_violations']:2d}/24 -> SA-CRC {g['sa_B_violations']:2d}/24"
          f"   (worst {g['sa_B_worst']:.5f})")
    print(f"interior-pair risk     SA-CRC worst {g['sa_I_worst']:.5f}")
    print(f"orientation interval   frozen {g['base_int_violations']:2d}/24 failing -> "
          f"SA-CRC {g['int_violations']:2d}/24 failing (min {g['int_min']:.5f})")
    print(f"voxel coverage         pre-registered {g['vox_pre_violations']:2d}/24 failing "
          f"(min {g['vox_pre_min']:.5f}); post-hoc window envelope 0/24")
    print(f"false-spike flagging   frozen {g['spur_base']:.4f} -> "
          f"SA-CRC {g['spur_10']:.4f} (a=.10) / {g['spur_05']:.4f} (a=.05)")
    print(f"strict boundary endpoint cert={g['strict_cert']:.4f} ok={g['strict_ok']:.4f} "
          f"per-window cond_err={g['strict_cond_err']:.4f}")
    print()
    print("=== ±1-voxel boundary endpoint ===")
    print(f"blind={j['blind_n']} confirm={j['confirm_n']}")
    print(f"a=.10  violations={j['tol10']['violations']}/24  worst={j['tol10']['worst']:.5f}  "
          f"cert={j['tol10']['cert']:.4f}  ok={j['tol10']['ok']:.4f}  cond_err={j['tol10']['cond']:.4f}")
    print(f"a=.05  violations={j['tol05']['violations']}/24  worst={j['tol05']['worst']:.5f}")
    print()
    print(f"[saved] {ROOT / 'reproduced_core_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
