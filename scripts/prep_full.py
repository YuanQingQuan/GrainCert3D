import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import io_data as io
import grains as gr

for raw, out, phase_hint in [
    ("data/raw/datasetA/PureIron.h5ebsd", "data/processed/PureIron_full.npz", 2),
    ("data/raw/datasetA/E309L.h5ebsd", "data/processed/E309L_full.npz", 2),
]:
    v = io.load_h5ebsd(raw)
    m = io.clean_mask(v)
    idx = np.nonzero(m)
    b = tuple(slice(i.min(), i.max() + 1) for i in idx)
    ph = io.dominant_phase(v)
    e = v["euler"][b]
    mm = m[b]
    pp = np.where(mm & (v["phase"][b] != ph), ph, v["phase"][b]).astype(np.int8)
    from crystal import euler_to_quat
    q = euler_to_quat(e[..., 0], e[..., 1], e[..., 2])
    sp = np.array([np.nan, v["dy"], v["dx"]])
    np.savez_compressed(out, quat=q, phase=pp, mask=mm, euler=e, spacing=sp)
    print(out, q.shape, "mask", mm.mean().round(3), "MB", Path(out).stat().st_size / 1e6)
    lab, n = gr.segment_grains(q, mm, 5.0, 16)
    print("  grains", n, "labelled", (lab > 0).mean().round(3))
    tab = gr.grain_table(lab, [1.0, 1.0, 1.0])
    print("  deq voxels p10/50/90", np.percentile(tab["deq"], [10, 50, 90]).round(1))
    np.savez_compressed(out.replace("_full.npz", "_full_seg.npz"), lab=lab.astype(np.int32),
                        deq=tab["deq"], aspect=tab["aspect"], centroid=tab["centroid"],
                        nb=gr.grain_neighbors(lab, mm))
