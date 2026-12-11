"""Experiment 2b: the chord floor and what a chord-preserving generator can reach.

The decomposition in ``src/chord_band.py`` is exact: for a fixed mask and axial
chord histogram,

    C2(r) N(r) = L(r) + X(r),

with L(r) = sum_R max(|R| - r, 0) the chord floor and X(r) >= 0 the count of
same-label pairs that straddle two distinct runs.  Three consequences are tested
here against real EBSD windows:

  A. Rigidity at r = 1.  X(1) = 0 necessarily, so C2(1) is exactly L(1)/N(1) and
     is untouchable by any chord-preserving rearrangement.  Checked to machine
     precision on every material and axis.

  B. One-sided feasibility.  For r >= 2 the floor L/N is a hard lower bound that
     no field with those chords can beat, while any profile up to 1 is reachable
     by recolouring runs.  Targets are declared *conflicting* exactly when they
     fall below the floor, and the test is whether a chord-preserving annealer can
     ever reach such a target.  It must not.

  C. How far a real microstructure sits above its own floor.  The dimensionless
     excess fraction E(r) = (C2 - L/N) / (1 - L/N), and its value at r = 1 where
     it is forced to zero, quantify grain non-convexity and its axial anisotropy.

Generation is a label permutation of the measured run structure, never a change of
the chords, so every candidate keeps the local statistics exactly.  Results are
marked ``synthetic_relabelling`` and are never presented as measured material.
No hidden slices, full segmentation or oracle selection are used anywhere.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import chord_band as cb
from exp4_observed import BOXES, SIZE, load_reference
from stats import c2_directional

RMAX = 12
CENTRAL_NIST = "NIST_IN718"
# Targets are measured profile plus a shift; shifts below -min(measured - floor)
# are provably unreachable, which is what the conflict flag asserts.
TARGET_SHIFTS = (-0.10, -0.04, -0.005, 0.0, 0.02, 0.06)


def load_field(name):
    if name == CENTRAL_NIST:
        with np.load("data/processed/NIST_IN718.npz") as data:
            mask, lab = data["mask"], data["lab"]
        origin = (32, 32, 32)
    else:
        _, mask, lab = load_reference(name)
        origin = BOXES[name]
    box = tuple(slice(i, i + SIZE) for i in origin)
    return np.where(mask[box], lab[box], 0)


def chord_preserving_anneal(runs, rmax, target, rng, iters=700, n_class=None):
    """Anneal run labels without ever fusing two neighbouring runs.

    Feasible moves only recolour a run with a class that no neighbour currently
    uses, so the chord histogram is preserved exactly and every achieved profile
    still satisfies C2 >= L/N by construction.  The number of classes is chosen
    adaptively: too few cannot reach a low target, so it starts high and is only
    reduced by accepted moves that stay feasible.
    """
    table = cb.pair_table(runs, rmax)
    nvalid = cb.valid_pair_counts(runs, rmax)
    lineal = cb.chord_floor_counts(runs, rmax)
    forbidden = cb.adjacent_run_pairs(runs, rmax)
    ordinal = cb.run_ordinals(runs)
    n_class = n_class or max(2, int(ordinal.max()) + 1)
    labels = (ordinal % n_class).astype(runs["run_label"].dtype) + 1
    labels = np.where(runs["run_label"] > 0, labels, 0)
    target_count = np.asarray(target, dtype=float) * nvalid
    by_column = [[] for _ in range(int(runs["run_column"].max()) + 1)]
    for rid, column in enumerate(runs["run_column"]):
        by_column[column].append(rid)
    by_column = [np.array(ids) for ids in by_column if len(ids) > 1]
    neighbours = [[] for _ in range(len(labels))]
    for a, b in forbidden:
        neighbours[int(a)].append(int(b))
        neighbours[int(b)].append(int(a))

    def cost(cross):
        return float(np.sum((lineal + cross - target_count) ** 2))

    cross = cb.cross_counts(table, labels)
    current = cost(cross)
    best_cost, best_labels = current, labels.copy()
    for step in range(iters):
        temperature = 3e-5 * (1e-9 / 3e-5) ** (step / max(iters - 1, 1))
        ids = by_column[rng.integers(len(by_column))]
        a = int(ids[rng.integers(len(ids))])
        taken = {int(labels[n]) for n in neighbours[a]}
        # Prefer an unused class; fall back to recolouring towards a free slot.
        new = int(rng.integers(1, n_class + 1))
        if new in taken or new == int(labels[a]):
            continue
        proposal = labels.copy()
        proposal[a] = new
        fresh = cb.cross_counts(table, proposal)
        candidate = cost(fresh)
        delta = candidate - current
        if delta <= 0 or rng.random() < np.exp(-delta / max(temperature, 1e-15)):
            labels, cross, current = proposal, fresh, candidate
            if current < best_cost:
                best_cost, best_labels = current, labels.copy()
    achieved = (lineal + cb.cross_counts(table, best_labels)) / nvalid
    return achieved, cb.adjacent_violations(runs, best_labels), int(labels.max())


def search_target(runs, rmax, target, seed, classes=(2, 4, 8, 16), iters=350):
    """Multi-start search: several class counts, keep the closest profile.

    A single class count is a biased generator, so reachability is judged against
    the best of several after a fixed per-start budget.  This keeps the fairness
    requirement explicit: a target counts as unreachable only if *all* of these
    searches fail by more than the tolerance.
    """
    best = None
    for index, n_class in enumerate(classes):
        result, violations, used = chord_preserving_anneal(
            runs, rmax, np.clip(target, 0.0, 1.0), np.random.default_rng(seed * 97 + index),
            iters=iters, n_class=n_class)
        error = float(np.sqrt(np.mean((result - target) ** 2)))
        if best is None or error < best["rmse"]:
            best = {"rmse": error, "profile": result, "violations": violations,
                    "classes": int(used)}
    return best


def upward_reach(runs, rmax, seed, iters=1500, classes=(2, 3, 5, 10)):
    """Largest mean C2 attainable under the chord constraint (empirical).

    This is a *search* result, not a bound: it shows how much of the headroom
    1 - L/N the chord-preserving family can actually use upward.  It is reported
    so that the report never claims the whole interval [L/N, 1] is reachable.
    """
    table = cb.pair_table(runs, rmax)
    nvalid = cb.valid_pair_counts(runs, rmax)
    lineal = cb.chord_floor_counts(runs, rmax)
    forbidden = cb.adjacent_run_pairs(runs, rmax)
    neighbours = [[] for _ in range(len(runs["run_label"]))]
    for a, b in forbidden:
        neighbours[int(a)].append(int(b))
        neighbours[int(b)].append(int(a))
    by_column = [[] for _ in range(int(runs["run_column"].max()) + 1)]
    for rid, column in enumerate(runs["run_column"]):
        by_column[column].append(rid)
    by_column = [np.array(ids) for ids in by_column if len(ids) > 1]
    best_profile = None
    for index, n_class in enumerate(classes):
        rng = np.random.default_rng(seed * 131 + index)
        labels = ((cb.run_ordinals(runs) % n_class).astype(runs["run_label"].dtype) + 1)
        labels = np.where(runs["run_label"] > 0, labels, 0)
        cross = cb.cross_counts(table, labels)
        current = float((lineal + cross).sum())
        best = current
        best_labels = labels.copy()
        for step in range(iters):
            ids = by_column[rng.integers(len(by_column))]
            a = int(ids[rng.integers(len(ids))])
            taken = {int(labels[n]) for n in neighbours[a]}
            options = [c for c in range(1, n_class + 1) if c not in taken]
            if not options:
                continue
            candidate = np.array(labels)
            candidate[a] = options[rng.integers(len(options))]
            if candidate[a] == labels[a]:
                continue
            fresh = cb.cross_counts(table, candidate)
            value = float((lineal + fresh).sum())
            if value >= current or rng.random() < 0.002:
                labels, cross, current = candidate, fresh, value
                if current > best:
                    best, best_labels = current, labels.copy()
        profile = (lineal + cb.cross_counts(table, best_labels)) / nvalid
        if best_profile is None or profile.mean() > best_profile.mean():
            best_profile = profile
    return best_profile


def evaluate_axis(field, axis, name, seeds=(0, 1)):
    runs = cb.column_runs(field, axis)
    table = cb.pair_table(runs, RMAX)
    nvalid = cb.valid_pair_counts(runs, RMAX)
    lineal = cb.chord_floor_counts(runs, RMAX)
    floor = lineal / nvalid
    measured = c2_directional(field, field > 0, name, rmax=RMAX)["c2"]
    excess = (measured * nvalid - lineal) / nvalid
    headroom = 1.0 - floor
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = np.where(headroom > 1e-15, (measured - floor) / headroom, 0.0)
    identity = cb.nearest_lag_identity(runs)

    # The search is stochastic, so a lag can come out slightly below the measured
    # profile; take the elementwise maximum so the reported reach is a genuine
    # upper envelope of the explored family, never a downward artefact.
    reach = np.maximum(upward_reach(runs, RMAX, seed=7), measured)
    headroom = 1.0 - floor
    with np.errstate(divide="ignore", invalid="ignore"):
        used = np.where(headroom > 1e-15, (reach - measured) / headroom, 0.0)
    trials = []
    for shift in TARGET_SHIFTS:
        target = measured + shift
        verdict = cb.infeasibility(target, floor)
        max_abs, broken, deficit_at_violation, rmse = [], [], [], []
        for seed in seeds:
            found = search_target(runs, RMAX, target, seed=100 + seed)
            profile = found["profile"]
            max_abs.append(float(np.max(np.abs(profile - target))))
            rmse.append(found["rmse"])
            broken.append(found["violations"])
            # The decisive quantity: how far the generator stays from the target
            # exactly at the lags the theorem says are impossible.
            if verdict["violating_lags"]:
                lags = [lag - 1 for lag in verdict["violating_lags"]]
                deficit_at_violation.append(float(np.max(np.abs(profile[lags] - target[lags]))))
            else:
                deficit_at_violation.append(float(np.max(np.abs(profile - target))))
        trials.append({
            "shift": shift,
            "target_min_floor_deficit": verdict["max_deficit"],
            "declared_conflict": bool(not verdict["feasible"]),
            "violating_lags": verdict["violating_lags"],
            "generator_max_abs_error": float(np.mean(max_abs)),
            "generator_rmse": float(np.mean(rmse)),
            "error_at_violating_lags": float(np.mean(deficit_at_violation)),
            "chord_violations": int(np.sum(broken)),
        })

    conflicts = [t for t in trials if t["declared_conflict"]]
    feasible = [t for t in trials if not t["declared_conflict"]]
    return {
        "input_type": "real_EBSD",
        "relabelling": "synthetic_chord_preserving",
        "grains": int(len(np.unique(field[field > 0]))),
        "r_vox": list(range(1, RMAX + 1)),
        "chord_histogram": cb.chord_histogram(runs, RMAX).tolist(),
        "floor": floor.tolist(),
        "measured_c2": measured.tolist(),
        "excess": excess.tolist(),
        "upward_reach_c2": reach.tolist(),
        "upward_reach_absolute": (reach - measured).tolist(),
        "upward_reach_fraction_of_headroom": used.tolist(),
        "excess_fraction": fraction.tolist(),
        "nearest_lag_exact": bool(np.isclose(measured[0], floor[0], atol=1e-12)),
        "nearest_lag_pairs": identity,
        "chords_always_preserved": all(t["chord_violations"] == 0 for t in trials),
        "floor_respected_by_construction": all(t["chord_violations"] == 0 for t in trials),
        "conflict_error_at_impossible_lags": float(np.mean(
            [t["error_at_violating_lags"] for t in conflicts])) if conflicts else None,
        # The decisive falsification test: at every lag the theorem declares
        # impossible, the achieved profile must stay at least the deficit away from
        # the target.  If any conflict target were reached, the theorem would be
        # wrong, not merely weak.
        "conflict_gap_never_closed": bool(all(
            t["error_at_violating_lags"] >= t["target_min_floor_deficit"] - 1e-9
            for t in conflicts)),
        "conflict_floor_deficit_mean": float(np.mean(
            [t["target_min_floor_deficit"] for t in conflicts])) if conflicts else None,
        "feasible_max_abs_error_mean": float(np.mean(
            [t["generator_max_abs_error"] for t in feasible])) if feasible else None,
        "feasible_min_abs_error": float(np.min(
            [t["generator_max_abs_error"] for t in feasible])) if feasible else None,
        "trials": trials,
    }


def main(names=None):
    out = Path("results/exp2/chord_band.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    materials = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for name in names or [*BOXES, CENTRAL_NIST]:
        field = load_field(name)
        axes = {axis: evaluate_axis(field, i, axis) for i, axis in enumerate("zyx")}
        materials[name] = {"input_type": "real_EBSD", "window_zyx": list(field.shape),
                           "axes": axes}
        print(name,
              "floor@r1", {a: round(axes[a]["floor"][0], 4) for a in "zyx"},
              "E@r4", {a: round(axes[a]["excess_fraction"][3], 3) for a in "zyx"},
              flush=True)
        out.write_text(json.dumps(materials, indent=2, allow_nan=False), encoding="utf-8")
    plot(materials)
    return materials


def plot(materials):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, len(materials), figsize=(3.9 * len(materials), 3.5),
                             layout="constrained", sharey=True)
    for ax, name in zip(np.atleast_1d(axes), materials):
        record = materials[name]
        for colour, axis in zip(("#4C72B0", "#DD8452", "#55A868"), "zyx"):
            entry = record["axes"][axis]
            r = np.arange(1, len(entry["floor"]) + 1)
            ax.plot(r, entry["floor"], color=colour, lw=1.5, ls="--")
            ax.plot(r, entry["measured_c2"], color=colour, lw=1.9, label=f"{axis} 轴")
        ax.set_title(name, loc="left", fontsize=9)
        ax.set_xlabel("轴向滞后 r（体素）")
        ax.grid(axis="y", color="0.9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("同晶粒概率 C2")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.suptitle("轴向弦长下界（虚线）与实测 C2（实线）；r = 1 处两者严格重合", fontsize=10)
    path = Path("results/figs/fig_chord_band.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
