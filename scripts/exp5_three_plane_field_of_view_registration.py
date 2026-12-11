"""Registration observability for incomplete three-plane measurement layouts."""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np

from exp5_three_plane_field_of_view_reconstruction import observe
from exp5_three_plane_field_of_view_transfer import OUTPUT as ACQUISITION, load


OUTPUT = Path("results/exp5/three_plane_field_of_view_registration.json")


def infer(sections, masks, actual):
    z,y,x=sections
    mz,my,mx=masks

    def pair(a,b,ma,mb):
        jointly=ma[:,None] & mb[None,:]
        agrees=np.all(a[:,None]==b[None,:],axis=-1)
        return ((jointly & ~agrees).sum(axis=-1).T,(jointly & agrees).sum(axis=-1).T)

    yz=pair(z,y,mz,my)
    xz=pair(z.transpose(1,0,2),x,mz.T,mx)
    xy=pair(y.transpose(1,0,2),x.transpose(1,0,2),my.T,mx.T)
    conflicts,hits=(a[:,:,None]+b[:,None,:]+c[None,:,:] for a,b,c in zip(yz,xz,xy))
    mask=conflicts==conflicts.min()
    strongest=hits[mask].max()
    ties=np.flatnonzero(mask & (hits==strongest))
    inferred=tuple(map(int,np.unravel_index(ties[0],conflicts.shape)))
    real=tuple(actual)
    assert conflicts[real]==0
    return {"estimated":inferred,"actual":real,"chosen_exact":inferred==real,
            "actual_tied_for_best":bool(mask[real] and hits[real]==strongest),
            "actual_shared_pixels":int(hits[real]),"max_shared_pixels":int(strongest),
            "tied_best_positions":len(ties)}


def main():
    old=json.loads(ACQUISITION.read_text(encoding="utf-8"))
    rows=[]
    for w in old["specimens"]:
        origin,(q,valid,_)=load(w["specimen"])
        assert list(origin)==w["origin_zyx"]
        rows.append({"specimen":w["specimen"],"rows":[]})
        for i,r in enumerate(w["rows"]):
            positions=r["plane_positions"]
            layouts=("core","spread","spread_rails") if i==1 else ("core","spread")
            arms={n:infer(*observe(q,valid,positions,n),positions) for n in layouts}
            rows[-1]["rows"].append(arms)
        print(w["specimen"],flush=True)
    temp=OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"orientation_comparison":"exact_shared_raster","specimens":rows},
                              indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(OUTPUT)


if __name__=="__main__":
    main()
