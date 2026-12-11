"""Evaluate observed endpoint labels as restricting the admissible grain paths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from exp4_external import load_input, sha256
from exp4_hybrid_indep import load_volume
from exp4_linked_sections import reconstruct, sampled_c2
from exp4_observed import cr, mx, track_sections
from exp7_cap_selection import PRIMARY, ROOT, score_path
from exp7_ia_interior import verify_code
from endpoint_paths import endpoint_paths
from section_flow import orientations_from_sections


def cases(specimen, report):
    if specimen == "Zircaloy4Nb_beta":
        for case in report["windows"]:
            y, x = case["origin_yx"]
            origin = [0, y, x]
            path = Path(f"data/processed/Zircaloy4Nb_beta_visible_189_{y}_{x}.npz")
            if sha256(path) != case["volume_sha256"]:
                raise ValueError(f"Unexpected volume version: {path}")
            with np.load(path, allow_pickle=False) as volume:
                yield origin, [volume[key] for key in ("quat", "mask", "lab")]
        return
    if specimen == "BeladiFerrite":
        # Read-only maps keep the full measured specimen out of Windows commit.
        keys = ("quat", "mask", "lab")
        with TemporaryDirectory(prefix="ebsd_beladi_source_") as folder:
            paths = [Path(folder) / f"{key}.npy" for key in keys]
            with ZipFile("data/processed/BeladiFerrite_full.npz") as archive:
                for path in paths:
                    with archive.open(path.name) as original, path.open("wb") as output:
                        shutil.copyfileobj(original, output, length=1 << 20)
            arrays = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths]
            try:
                for case in report["windows"]:
                    origin = case["origin_zyx"]
                    tile = tuple(slice(o, o + 64) for o in origin)
                    yield origin, [array[tile].copy() for array in arrays]
            finally:
                for array in arrays:
                    array._mmap.close()
        return
    if specimen == "AA6014_IA_interior":
        *arrays, _, digest = load_input(Path("data/processed/AA6014_IA_interior.npz"),
                                        Path("_audit/aa6014_ia_interior.json"))
        if digest != report["input_sha256"]:
            raise ValueError("External FCC volume changed")
    else:
        arrays = load_volume(specimen)
    for case in report["windows"]:
        origin = case["origin_zyx"]
        tile = tuple(slice(o, o + 64) for o in origin)
        yield origin, [array[tile] for array in arrays]


def evaluate(q, valid, reference, keep):
    with TemporaryDirectory(prefix="ebsd_endpoint_results_") as folder:
        return evaluate_spooled(q, valid, reference, keep, Path(folder))


def evaluate_spooled(q, valid, reference, keep, folder):
    measured, mask = q[keep].copy(), valid[keep]
    measured[~mask] = (1, 0, 0, 0)
    tracks = track_sections(measured, mask)
    common, hidden = valid & (reference > 0), np.ones_like(valid)
    hidden[keep] = False
    hidden_indexed = hidden & valid
    names = []

    def save_candidate(name, pred, lab):
        for i, z in enumerate(keep):
            np.testing.assert_array_equal(pred[z], measured[i])
        common[...] &= lab > 0
        names.append(name)
        np.save(folder / f"{name}_q.npy", pred, allow_pickle=False)
        np.save(folder / f"{name}_lab.npy", lab, allow_pickle=False)

    candidates = reconstruct(measured, mask, keep, valid.shape)
    while candidates:
        name, (pred, lab, _) = candidates.popitem()
        save_candidate(name, pred, lab)
    del pred, lab
    paths = endpoint_paths(measured, tracks, keep, valid.shape)
    while paths:
        name, lab = paths.popitem()
        save_candidate(name, orientations_from_sections(measured, tracks, keep, lab), lab)
    del lab
    use = common & hidden
    target_c2 = sampled_c2(reference, common, hidden)
    results = {}
    for name in names:
        pred = np.load(folder / f"{name}_q.npy", mmap_mode="r", allow_pickle=False)
        lab = np.load(folder / f"{name}_lab.npy", mmap_mode="r", allow_pickle=False)
        angle = cr.misorientation_angle(pred[use], q[use])
        faces = mx.interface_face_scores(lab, reference, common, hidden)
        c2 = sampled_c2(lab, common, hidden) - target_c2
        results[name] = {"hidden_deg": float(angle.mean()), "face_f1": faces["exact_f1_micro"],
                         "hidden_c2_rmse_zyx": np.sqrt(np.mean(c2**2, axis=1)).tolist(),
                         "coverage": float(np.mean(lab[hidden_indexed] > 0))}
        del pred, lab
    return {"metrics": results, "common_hidden_voxels": int(use.sum())}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--specimen", choices=PRIMARY, required=True)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    specimen = args.specimen
    keep = verify_code()
    path = score_path(specimen)
    source = json.loads(path.read_text(encoding="utf-8"))
    if "keep" in source:
        np.testing.assert_array_equal(source["keep"], keep)
    output_path = ROOT / f"endpoint_paths_{specimen}.json"
    out = {"specimen": specimen, "window_source_sha256": sha256(path), "keep": keep.tolist(), "windows": []}
    if args.resume and output_path.is_file():
        saved = json.loads(output_path.read_text(encoding="utf-8"))
        if any(saved[key] != out[key] for key in ("specimen", "window_source_sha256", "keep")):
            raise ValueError("Resume data differs from current frozen protocol")
        out = saved
    for index, (origin, data) in enumerate(cases(specimen, source)):
        if index < len(out["windows"]):
            if out["windows"][index]["origin_zyx"] != origin:
                raise ValueError("Prior window ordering changed")
            continue
        row = {"origin_zyx": origin, **evaluate(*data, keep)}
        out["windows"].append(row)
        print(specimen, origin, {k: (round(v["hidden_deg"], 4), round(v["face_f1"], 4))
                                for k, v in row["metrics"].items()}, flush=True)
        staged = output_path.with_suffix(".partial")
        staged.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
        staged.replace(output_path)


if __name__ == "__main__":
    main()
