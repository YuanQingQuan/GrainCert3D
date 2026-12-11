import json
from pathlib import Path

print("=== stereology (main + check) ===")
for mat in ("PureIron", "E309L", "SmallIN100", "NIST_IN718", "BeladiFerrite"):
    for suffix in ("", "_check"):
        p = Path(f"results/exp5/stereology_{mat}{suffix}.json")
        d = json.loads(p.read_text(encoding="utf-8"))
        for i, r in enumerate(d["runs"]):
            s = r["scores"]
            print(f"{mat}{suffix} run{i} sel={r['selected']} guard={r['guarded']} "
                  f"offsets {r['estimated_offsets']} vs {r['true_offsets']} "
                  f"hidden: nn={s['nearest_plane']['hidden_deg']:.2f} "
                  f"sel={s['selected']['hidden_deg']:.2f} guard={s['guarded']['hidden_deg']:.2f} "
                  f"spear={r['spread_error_spearman']}")

print("\n=== equal volume swaps ===")
d = json.loads(Path("results/exp3/equal_volume_swaps.json").read_text(encoding="utf-8"))
for mat, v in d.items():
    print(mat, "swaps", len(v["equal_volume_opposite_mark_swaps"]),
          "family", v.get("tailored_family_size"), "gated", v.get("no_new_sub5_degree_contact_count"),
          "bin", v.get("also_same_10_degree_bin_on_every_contact_count"))
    for ax, r in v["ranges"].items():
        print(f"  {ax}: ref={r['reference']:.3f} range=[{r['minimum']:.3f},{r['maximum']:.3f}] "
              f"unrestr=[{r['unrestricted'][0]:.3f},{r['unrestricted'][1]:.3f}] "
              f"bins=[{r['also_same_angle_bins'][0]:.3f},{r['also_same_angle_bins'][1]:.3f}]")
    print("  joint:", v["joint_max"])

print("\n=== shape covariogram ===")
d = json.loads(Path("results/exp2/shape_covariogram.json").read_text(encoding="utf-8"))
for mat, v in d.items():
    print(mat, "identity_matches", v["independent_grain_translation_identity_matches"],
          "stress_symdiff", v["sum_of_grain_symmetric_differences"])
    for ax, r in v["axes"].items():
        print(f"  {ax}: stress changes {r['stress_absolute_changes']}")
