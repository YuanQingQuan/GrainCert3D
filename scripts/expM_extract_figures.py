"""ExpM: extract the figures of the 2025-2026 paper set into one PNG per figure.

The PDFs are third-party downloads (untrusted data).  This script only parses them with PyMuPDF; it never executes
anything from them.  Run it isolated:

    python -I scripts/expM_extract_figures.py papers_2526/manifest.json

(`-I` keeps the working directory off sys.path; the two third-party packages live in the per-user site-packages,
which is appended explicitly below.)

For every caption block of the form "Figure N:" / "Fig. N." the script
  * collects the raster images on the same page that belong to that caption (nearest by vertical gap, must overlap
    horizontally), renders the union of their bounding boxes from the page at ~200 dpi (so vector labels drawn on top
    of the rasters are included),
  * if the figure is pure vector (no raster image), renders the region between the caption and the nearest text block
    above it,
  * writes one PNG per figure plus a contact sheet per paper and an index JSON.

Output: papers_2526/figs/<id>/{figNN.png, _contact.png, index.json}
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.append(os.path.expanduser(r"~\AppData\Roaming\Python\Python313\site-packages"))

import pymupdf
from PIL import Image, ImageDraw

CAP_STRICT = re.compile(r"^\s*(Fig(?:ure)?\.?\s*(\d+))\s*[:.]\s*", re.I)
CAP_LOOSE = re.compile(r"^\s*(Fig(?:ure)?\.?\s*(\d+))\s+(?:[a-z]\s+)?(?=[A-Z(])")
CAP_EXT = re.compile(r"^\s*(Extended\s+Data\s+Fig(?:ure)?\.?\s*(\d+))\s+(?:[a-z]\s+)?(?=[A-Z(|])", re.I)
CAP_SUP = re.compile(r"^\s*(Supplementary\s+Fig(?:ure)?\.?\s*(\d+))\s+(?:[a-z]\s+)?(?=[A-Z(|])", re.I)
BODY = re.compile(r"\b(shows?|illustrates?|summari[sz]es?|presents?|provides?|depicts?|reports?|demonstrates?|"
                  r"indicates?|suggests?|compares?|gives?|lists?)\b", re.I)
MIN_W, MIN_H, MIN_AREA = 180, 120, 40_000
MAX_GAP = 420.0


def caption_match(text):
    """Return (label, prefix, number) for a caption block, else None.

    'Figure 3:' is always a caption; 'Fig. 1 Model architecture' is one too, unless the words right after the
    number read like running text ('Fig. 3 summarizes ...', 'Fig. 4 (a) shows ...').  Extended-data and
    supplementary figures get the prefixes E and S.
    """
    m = CAP_STRICT.match(text)
    if m:
        return m.group(1), "", int(m.group(2))
    for rx, prefix in ((CAP_EXT, "E"), (CAP_SUP, "S")):
        m = rx.match(text)
        if m and not BODY.search(text[m.end():m.end() + 80]):
            return m.group(1), prefix, int(m.group(2))
    m = CAP_LOOSE.match(text)
    if m and len(text) <= 1600 and not BODY.search(text[m.end():m.end() + 80]):
        return m.group(1), "", int(m.group(2))
    return None


def boxes(page):
    """(text blocks, image infos with a real xref and a sane size) of one page."""
    blocks = []
    for b in page.get_text("blocks"):
        if len(b) >= 6 and b[6] == 0 and (b[4] or "").strip():
            blocks.append({"bbox": pymupdf.Rect(b[:4]), "text": " ".join(b[4].split())})
    images = []
    seen = set()
    for info in page.get_image_info(xrefs=True):
        xref = int(info.get("xref") or 0)          # 0 = inline image (no xref); its bbox is still usable
        w, h = int(info.get("width", 0)), int(info.get("height", 0))
        if w < MIN_W or h < MIN_H or w * h < MIN_AREA:
            continue
        r = pymupdf.Rect(info["bbox"]) & page.rect
        if r.is_empty:
            continue
        if r.width * r.height > 0.95 * page.rect.width * page.rect.height:
            continue
        key = (xref, round(r.x0), round(r.y0), round(r.x1), round(r.y1))
        if key in seen:
            continue
        seen.add(key)
        images.append({"bbox": r, "w": w, "h": h, "xref": xref})
    return blocks, images


def captions(blocks):
    """Caption blocks (merged with the following line when the number sits alone on its block)."""
    out = []
    for i, b in enumerate(blocks):
        hit = caption_match(b["text"])
        if not hit:
            continue
        label, prefix, num = hit
        out.append({"label": label, "prefix": prefix, "num": num, "key": f"{prefix}{num}",
                    "text": b["text"][:1200], "bbox": pymupdf.Rect(b["bbox"])})
    return out


def dist(a, b):
    """Distance between an image box and a caption box: vertical gap plus a quarter of the horizontal gap.

    Journals put captions below/above a figure, but some (Springer) put a narrow caption beside the figure in the
    same horizontal band; that case must score 0 vertically.
    """
    v_over = min(a.y1, b.y1) - max(a.y0, b.y0)
    h_over = min(a.x1, b.x1) - max(a.x0, b.x0)
    v = 0.0 if v_over > 0 else (b.y0 - a.y1 if a.y1 <= b.y0 else a.y0 - b.y1)
    h = 0.0 if h_over > 0 else min(abs(a.x0 - b.x1), abs(b.x0 - a.x1))
    return v + 0.25 * h


def assign(images, caps):
    groups = {i: [] for i in range(len(caps))}
    for img in images:
        gaps = [dist(img["bbox"], c["bbox"]) for c in caps]
        k = int(min(range(len(gaps)), key=lambda i: gaps[i]))
        if gaps[k] <= MAX_GAP:
            groups[k].append(img)
    return groups


def render(page, rect, path, dpi=200):
    rect = pymupdf.Rect(rect) & page.rect
    if rect.is_empty or rect.width < 40 or rect.height < 40:
        return None
    scale = min(1.0, 3600.0 / max(rect.width * dpi / 72.0, 1.0))
    pix = page.get_pixmap(clip=rect, dpi=max(96, int(dpi * scale)), alpha=False)
    pix.save(str(path))
    return pix.width, pix.height


def drawing_union(page, cap):
    """Union of the vector paths above the caption, or below it when nothing plausible sits above."""
    groups = {"above": [], "below": []}
    for d in page.get_drawings():
        r = d["rect"]
        if r.width < 1 or r.height < 1:
            continue
        if min(r.x1, cap.x1) - max(r.x0, cap.x0) < -14:
            continue
        if r.y1 <= cap.y0 + 3 and cap.y0 - r.y1 < 430:
            groups["above"].append(r)
        elif r.y0 >= cap.y1 - 3 and r.y0 - cap.y1 < 430:
            groups["below"].append(r)
    best = None
    for boxes in groups.values():
        if not boxes:
            continue
        u = pymupdf.Rect(boxes[0])
        for r in boxes[1:]:
            u |= r
        if u.width < 60 or u.height < 40:
            continue
        if best is None or u.get_area() > best.get_area():
            best = u
    return best


def paper(pdf: Path, outdir: Path):
    doc = pymupdf.open(str(pdf))
    outdir.mkdir(parents=True, exist_ok=True)
    figs, used_keys, used_nums = [], set(), set()
    for pno, page in enumerate(doc):
        blocks, images = boxes(page)
        caps = captions(blocks)
        if not caps:
            if images:                                  # uncaptioned panels (appendix, graphical abstract)
                rect = pymupdf.Rect(images[0]["bbox"])
                for im in images[1:]:
                    rect |= im["bbox"]
                rect = pymupdf.Rect(rect.x0 - 10, rect.y0 - 10, rect.x1 + 10, rect.y1 + 10)
                f = outdir / f"page{pno + 1:02d}_panel.png"
                size = render(page, rect, f)
                if size:
                    figs.append({"fig": None, "page": pno + 1, "caption": "", "file": f.name,
                                 "w": size[0], "h": size[1], "n_images": len(images), "kind": "panel"})
            continue
        groups = assign(images, caps)
        for cap, imgs in zip(caps, groups.values()):
            num, prefix = cap["num"], cap["prefix"]
            if cap["key"] in used_keys:                 # repeated caption (running header) - keep the first
                continue
            if imgs:
                rect = pymupdf.Rect(imgs[0]["bbox"])
                for im in imgs[1:]:
                    rect |= im["bbox"]
                rect = pymupdf.Rect(rect.x0 - 12, rect.y0 - 12, rect.x1 + 12, rect.y1 + 12) | cap["bbox"]
                kind = "raster"
            else:                                       # vector figure
                du = drawing_union(page, cap["bbox"])
                if du is not None:
                    rect = pymupdf.Rect(du.x0 - 10, du.y0 - 10, du.x1 + 10, du.y1 + 10) | cap["bbox"]
                else:                                   # no vector paths: fall back to the text-block heuristic
                    above = [b["bbox"] for b in blocks if b["bbox"].y1 <= cap["bbox"].y0 + 2
                             and min(b["bbox"].x1, cap["bbox"].x1) - max(b["bbox"].x0, cap["bbox"].x0) > -8]
                    top = max([b.y1 for b in above], default=page.rect.y0 + 30) + 4
                    if cap["bbox"].y0 - top < 70:       # caption above the figure
                        below = [b["bbox"] for b in blocks if b["bbox"].y0 >= cap["bbox"].y1 - 2
                                 and min(b["bbox"].x1, cap["bbox"].x1) - max(b["bbox"].x0, cap["bbox"].x0) > -8]
                        bot = min([b.y0 for b in below], default=page.rect.y1 - 20) - 4
                        rect = pymupdf.Rect(cap["bbox"].x0 - 12, cap["bbox"].y0 - 12, cap["bbox"].x1 + 12, bot)
                    else:
                        rect = pymupdf.Rect(cap["bbox"].x0 - 12, top, cap["bbox"].x1 + 12, cap["bbox"].y1 + 6)
                kind = "vector_render"
            if rect.height < 45 or rect.width < 40:      # degenerate region -> the whole page is the safe fallback
                rect, kind = pymupdf.Rect(page.rect), "page_render"
            f = outdir / f"fig{prefix}{num:02d}.png"
            size = render(page, rect, f)
            if not size:
                continue
            used_keys.add(cap["key"])
            if not prefix:
                used_nums.add(num)
            figs.append({"fig": num, "prefix": prefix, "label": cap["label"], "page": pno + 1, "caption": cap["text"], "file": f.name,
                         "w": size[0], "h": size[1], "n_images": len(imgs), "kind": kind})
    # de-duplicate file names when two pages carry the same figure number (keep both with a page suffix)
    for rec in figs:
        f = outdir / rec["file"]
        if sum(1 for r in figs if r["file"] == rec["file"]) > 1:
            new = f"fig{rec['prefix']}{rec['fig']:02d}_p{rec['page']:02d}.png"
            if (outdir / new).exists():
                new = f"fig{rec['prefix']}{rec['fig']:02d}_p{rec['page']:02d}_{rec['w']}.png"
            if f.exists():
                f.replace(outdir / new)
            rec["file"] = new
    index = {"pdf": str(pdf), "pages": doc.page_count, "figures": figs,
             "numbers": sorted(used_nums), "missing": [n for n in range(1, (max(used_nums) if used_nums else 0) + 1) if n not in used_nums]}
    (outdir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    contact(outdir, figs)
    doc.close()
    return index


def contact(outdir: Path, figs):
    pics = [f for f in figs if f["fig"] is not None and (outdir / f["file"]).exists()]
    if not pics:
        return
    cols, tw = 3, 330
    thumbs = []
    for rec in pics:
        im = Image.open(outdir / rec["file"]).convert("RGB")
        s = min(tw / im.width, tw / im.height)
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))))
        thumbs.append((rec, im))
    rows = (len(thumbs) + cols - 1) // cols
    rh = max(im.height for _, im in thumbs) + 26
    sheet = Image.new("RGB", (cols * tw + 20, rows * rh + 20), "white")
    dr = ImageDraw.Draw(sheet)
    for k, (rec, im) in enumerate(thumbs):
        x, y = 10 + (k % cols) * tw, 10 + (k // cols) * rh
        sheet.paste(im, (x, y + 20))
        lab = rec.get("label") or f"Fig {rec['fig']}"
        dr.text((x, y + 4), f"{lab[:24]} (p.{rec['page']})", fill="black")
    sheet.save(outdir / "_contact.png")


def main():
    manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    root = Path("papers_2526/figs")
    rows = []
    for e in manifest["papers"]:
        outdir = root / e["id"]
        idx = paper(Path(e["pdf"]), outdir)
        ext = [f for f in idx["figures"] if f.get("prefix") == "E"]
        rows.append({"id": e["id"], "title": e["title"], "year": e["year"], "venue": e["venue"],
                     "pages": idx["pages"], "n_figs": len(idx["numbers"]), "n_ext": len(ext),
                     "figs": idx["numbers"], "ext": [f["fig"] for f in ext], "missing": idx["missing"]})
        print(f"{e['id']:42s} pages {idx['pages']:3d} | main figs {len(idx['numbers']):2d} {idx['numbers']} "
              f"| extended {len(ext)} {[f['fig'] for f in ext]} | missing {idx['missing']}", flush=True)
    (root / "summary.json").write_text(json.dumps({"papers": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# 2025–2026 论文图片抽取清单", "",
             "| # | 论文 | 年 | 页 | 主图数 | 图号 | 扩展数据图 | 缺号 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| [{r['id']}]({r['id']}/_contact.png) | {r['title']} | {r['year']} | {r['pages']} | {r['n_figs']} | "
                     f"{r['figs']} | {r['n_ext']} {r['ext']} | {r['missing']} |")
    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nwrote", root / "README.md")


if __name__ == "__main__":
    main()
