import json

for m in ("PureIron", "E309L"):
    d = json.load(open(f"results/exp4/recon_{m}.json", encoding="utf-8"))
    print("==", m, "truth", d["_truth"])
    for k in ("2x", "4x", "8x"):
        meta = d[k]["_meta"]
        print(f" rate {k} kept {meta['n_known']} sec {meta['seconds']:.1f}")
        for meth in ("nn", "nn_grain", "euler", "slerp", "morph", "morph_sdf",
                     "morph_noaug", "grow", "morph_merge"):
            r = d[k][meth]
            g = r["grains"]
            print(f"   {meth:12s} ori={r['orientation']['mean_deg']:.2f} "
                  f"hid={r['hidden_mean_deg']:.2f} known={r['known_mean_deg']:.2f} "
                  f"bIoU={r['boundary_iou']:.2f} cnt={r['boundary']['count_ratio']:.2f} "
                  f"deq={g['deq_mean_rec']:.1f} ks={g['ks_stat']:.2f} "
                  f"ksb={g.get('ks_big', float('nan')):.2f} Sx={r['sv']['x']:.4f} "
                  f"c2={r['c2_x_rmse']:.4f} mape={r.get('euler_mape_pct', float('nan')):.1f}")
