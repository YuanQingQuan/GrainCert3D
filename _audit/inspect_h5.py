import json
import sys
import h5py
import numpy as np


def walk(node, path="", depth=0, maxdepth=4):
    rows = []
    if depth > maxdepth:
        return rows
    for k in node.keys():
        item = node[k]
        p = f"{path}/{k}"
        if isinstance(item, h5py.Dataset):
            attrs = {a: str(item.attrs[a]) for a in item.attrs}
            rows.append({"path": p, "shape": list(item.shape), "dtype": str(item.dtype),
                         "attrs": attrs})
        else:
            attrs = {a: str(item.attrs[a]) for a in item.attrs if a != "H5PATH"}
            rows.append({"path": p, "group": True, "attrs": attrs})
            rows.extend(walk(item, p, depth + 1, maxdepth))
    return rows


def main(paths):
    out = {}
    for path in paths:
        with h5py.File(path, "r") as f:
            rows = walk(f, "", 0, 5)
            out[path] = rows
            print("=" * 80)
            print(path, "root attrs:", {a: str(f.attrs[a]) for a in f.attrs})
            for r in rows:
                if r.get("group"):
                    print(f"{r['path']}  [group] {r['attrs'] if r['attrs'] else ''}")
                else:
                    print(f"{r['path']}  shape={r['shape']} dtype={r['dtype']} attrs={r['attrs']}")
    with open("h5_structure.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
