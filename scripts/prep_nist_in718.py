"""Extract a native 128^3 EBSD crop from the public NIST IN718 HDF5 object."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "_audit")]
from crystal import euler_to_quat
from http_hdf import HTTPHDF

URL = ("https://data.nist.gov/od/ds/ark:/88434/mds2-2767/Reconstructed%20Data%20with%20Analysis/"
       "9%20-%20EBSD_2um_OrientationAnalysis_2deg.dream3d")
SIZE = 128
WORKERS = 4
BUDGET = 135_000_000
FIELDS = ("EulerAngles", "Phases", "FeatureIds", "SampleVoxels")


def section_range(layout, z, y):
    base, (_, rows, cols, channels), dtype = layout
    stride = cols * channels * dtype.itemsize
    start = base + (int(z) * rows + y) * stride
    return start, start + SIZE * stride


def read_group(url, etag, layouts, origin, indices, budget):
    _, y, x = origin
    segments = {name: [] for name in layouts}
    with HTTPHDF(url, budget=budget) as source:
        if source.validator != etag:
            raise OSError("Repository object changed between metadata and voxel extraction")
        for name, layout in layouts.items():
            _, (_, _, cols, channels), dtype = layout
            for z in indices:
                start, stop = section_range(layout, z, y)
                tiles = np.frombuffer(source.get_range(start, stop), dtype=dtype).reshape(SIZE, cols, channels)
                segments[name].append(tiles[:, x:x + SIZE].copy())
        return {name: np.stack(slices) for name, slices in segments.items()}, source.transferred, source.requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-existing", action="store_true",
                        help="Hash an existing crop and verify the source metadata without fetching voxel ranges")
    args = parser.parse_args()
    with HTTPHDF(URL, budget=3_000_000) as source, h5py.File(source, "r") as file:
        container = file["DataContainers/EBSDDataContainer"]
        layouts = {}
        for name in FIELDS:
            field = container["CellData"][name]
            if field.chunks is not None or field.id.get_offset() is None or field.is_virtual or field.external:
                raise ValueError(f"Unrecognised raw HDF5 layout for {name}")
            layouts[name] = (field.id.get_offset(), field.shape, field.dtype)
        geometry = container["_SIMPL_GEOMETRY"]
        spacing = geometry["SPACING"][:][::-1].tolist()
        source_origin = geometry["ORIGIN"][:][::-1].tolist()
        strings = container["CellEnsembleData/MaterialName"].asstr()[:].tolist()
        symmetry = container["CellEnsembleData/CrystalStructures"][:].ravel().tolist()
        shape = layouts["EulerAngles"][1][:3]
        # Choose the geometric centre before looking at orientation or performance.
        origin = tuple((n - SIZE) // 2 for n in shape)
        if any(origin[i] < 0 for i in range(3)):
            raise ValueError(f"Source extent {shape} is smaller than the chosen crop")
        if any(layout[1][:3] != shape for layout in layouts.values()):
            raise ValueError("NIST voxel arrays do not share the same geometry")
        expected_z = np.arange(origin[0], origin[0] + SIZE)
        range_bytes = sum(section_range(layout, 0, origin[1])[1] -
                          section_range(layout, 0, origin[1])[0] for layout in layouts.values())
        predicted_transfer = source.transferred + range_bytes * SIZE + WORKERS
        if predicted_transfer > BUDGET:
            raise ValueError(f"Planned extraction would transfer {predicted_transfer:,} bytes")
        print("shape", shape, "origin", origin, "spacing", spacing, "phases", strings, symmetry,
              "planned bytes", predicted_transfer, flush=True)
        url, etag, source_size = source.url, source.validator, source.size
        amount, requests = source.transferred, source.requests

    phase_id = 1
    if symmetry[phase_id] != 1 or strings[phase_id] != "Ni":
        raise ValueError(f"Unexpected phase metadata: {strings}, {symmetry}")
    path = ROOT / "data/processed/NIST_IN718.npz"
    record = {
        "source": URL, "doi": "10.18434/mds2-2767", "repository_etag": etag,
        "source_file_bytes": source_size, "planned_extraction_range_bytes": int(predicted_transfer),
        "source_shape_zyx": shape, "source_origin_um_zyx": source_origin, "spacing_um_zyx": spacing,
        "crop_origin_vox_zyx": origin, "crop_shape_zyx": [SIZE] * 3,
        "phase_names": strings, "dream3d_crystal_structure_codes": symmetry, "indexed_phase_id": phase_id,
        "euler": "Bunge radians to (w,x,y,z) quaternion",
    }
    if args.audit_existing:
        # An operator can regenerate the source audit without another bulk read.
        with np.load(path) as crop:
            valid, lab = crop["mask"], crop["lab"]
            if (valid.shape != (SIZE,) * 3 or lab.shape != valid.shape or
                    not np.allclose(crop["spacing_um"], spacing) or
                    np.any(crop["phase"][valid] != phase_id) or valid.mean() < .8):
                raise ValueError("Existing crop does not match the extraction geometry and indexed phase")
        record["audit_mode"] = "metadata verified after extraction; raw field hashes not recomputed"
        record["metadata_bytes_transferred_for_audit"] = int(amount)
        finish_record(path, record, valid, lab)
        return

    with ThreadPoolExecutor(WORKERS) as pool:
        groups = [pool.submit(read_group, url, etag, layouts, origin, part, range_bytes * len(part) + 1)
                  for part in np.array_split(expected_z, WORKERS)]
        pieces = [future.result() for future in groups]
    amount += sum(p[1] for p in pieces)
    requests += sum(p[2] for p in pieces)
    arrays = {name: np.concatenate([p[0][name] for p in pieces], axis=0) for name in layouts}
    euler = arrays["EulerAngles"]
    phase = arrays["Phases"][..., 0]
    sample = arrays["SampleVoxels"][..., 0].astype(bool)
    labels = arrays["FeatureIds"][..., 0]
    # The centre-plane audit finds phase 1 throughout the selected region.
    # Other Ni codes in this archive are kept outside the scoring mask.
    valid = (phase == phase_id) & sample & np.isfinite(euler).all(axis=-1)
    if valid.mean() < 0.8:
        raise ValueError(f"Geometric centre lacks sufficient indexed IN718 coverage: {valid.mean():.4f}")
    valid_angles = euler[valid]
    if np.min(valid_angles) < -1e-4 or np.any(np.max(valid_angles, axis=0) > np.array([2*np.pi, np.pi, 2*np.pi]) + 1e-4):
        raise ValueError("Valid Euler angles are not in the expected Bunge radian ranges")
    degrees = np.degrees(np.where(valid[..., None], euler, 0))
    quat = euler_to_quat(*np.moveaxis(degrees, -1, 0))
    labels = np.where(valid, labels, 0)
    retained_ids = np.unique(labels[labels > 0])
    lab = np.zeros(valid.shape, dtype=np.int32)
    lab[labels > 0] = np.searchsorted(retained_ids, labels[labels > 0]) + 1
    np.savez_compressed(path, quat=quat.astype(np.float32), mask=valid, lab=lab,
                        phase=phase.astype(np.uint8), spacing_um=spacing)
    record.update(range_bytes_transferred=int(amount), range_requests=int(requests),
                  voxel_field_sha256={name: hashlib.sha256(array.tobytes(order="C")).hexdigest()
                                      for name, array in arrays.items()})
    finish_record(path, record, valid, lab)


def finish_record(path, record, valid, lab):
    grains = int(np.count_nonzero(np.unique(lab) > 0))
    record.update(valid_fraction=float(valid.mean()),
                  fraction_valid_without_grain_id=float(np.mean(lab[valid] == 0)),
                  publisher_grains_intersecting_crop=grains,
                  npz_bytes=path.stat().st_size)
    with path.open("rb") as stream:
        record["npz_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (ROOT / "_audit/nist_in718_audit.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("indexed fraction", record["valid_fraction"], "grains", grains,
          "NPZ bytes", path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
