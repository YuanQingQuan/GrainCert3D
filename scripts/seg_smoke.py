import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import grains as gr  # noqa: E402

d = np.load(sys.argv[1])
q, mask, phase = d["quat"], d["mask"], d["phase"]
spacing = d["spacing"]
spacing = [float(s) if s > 0 else float("nan") for s in spacing]
# for morphology use voxel units where spacing is unknown
sp = [1.0 if not np.isfinite(s) else s for s in spacing]
t0 = time.time()
lab, n = gr.segment_grains(q, mask, threshold=5.0, min_voxels=16)
print(f"grains={n} time={time.time()-t0:.1f}s  labelled fraction={(lab>0).mean():.3f}")
tab = gr.grain_table(lab, sp)
print("median deq(voxel)", np.median(tab["deq"]), "max", tab["deq"].max())
print("aspect p50/p95", np.percentile(tab["aspect"], [50, 95]))
nb = gr.grain_neighbors(lab, mask)
print("adjacency edges", len(nb), "mean neighbours", 2 * len(nb) / max(n, 1))
sv = gr.boundary_area_density(lab, [1.0, 1.0, 1.0])
print("SV per voxel (x,y,z):", sv["SV"], "face counts", sv["face_counts"])
np.savez_compressed(sys.argv[2], lab=lab.astype(np.int32), mask=mask, deq=tab["deq"],
                    aspect=tab["aspect"], centroid=tab["centroid"], nb=nb)
print("saved", sys.argv[2])
