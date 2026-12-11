"""Run ScoringVisualization_wholeSection_local.ipynb once per tissue section.

The notebook is never modified: each run executes an in-memory copy with TISSUE (and FIG_ROOT) swapped
in cell 2, so every section gets the same settings. Output:
    <OUT_ROOT>/<TISSUE>/...           the notebook's three figures, csv, parquet (as for a manual run)
    <OUT_ROOT>/_logs/<TISSUE>.txt     everything the notebook printed (summary block included)
    <OUT_ROOT>/_logs/<TISSUE>.error   the traceback, if that section failed
    <OUT_ROOT>/hotspots_allSections.pdf   Figure 2 (__slide.png) of every section, one page each, by condition

Usage (spatial_cpu_py311 env):
    python run_wholeSection_allSections.py                  # all sections, 4 at a time
    python run_wholeSection_allSections.py NoTx_1_1 CyT72_2_4   # just these
"""
import re
import sys
import json
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "ScoringVisualization_wholeSection_local.ipynb"
PROJ = Path("/Users/janzules/Roselab/Spatial/CAR_T")
ZARR = PROJ / "data/zarrFiles/1_C2l_annotations_400"
OUT_ROOT = PROJ / "figures/R01_submission/SPP1_CD44_wholeSection_allSections"
KERNEL = "spatial_cpu_py311"
N_WORKERS = 4
CONDITION_ORDER = ["NoTx", "CyPSCA", "CyT72", "RTCyPSCA", "RTCyT72"]


def all_tissues():
    return sorted(p.name.removesuffix("_hires_tissue_image") for p in (ZARR / "images").iterdir()
                  if p.name.endswith("_hires_tissue_image"))


def sort_key(t):
    cond, loc, rep = t.rsplit("_", 2)
    return (CONDITION_ORDER.index(cond) if cond in CONDITION_ORDER else 99, cond, int(loc), int(rep))


def run_one(tissue):
    nb = nbformat.read(NOTEBOOK, as_version=4)
    cell = next(c for c in nb.cells if c.cell_type == "code" and re.search(r"^TISSUE = ", c.source, re.M))
    cell.source = re.sub(r'^TISSUE = "[^"]*"', f'TISSUE = "{tissue}"', cell.source, flags=re.M)
    cell.source = re.sub(r'^FIG_ROOT = .*$', f'FIG_ROOT = Path({str(OUT_ROOT)!r})', cell.source, flags=re.M)
    log_dir = OUT_ROOT / "_logs"
    err = log_dir / f"{tissue}.error"
    try:
        NotebookClient(nb, kernel_name=KERNEL, timeout=1800, resources={"metadata": {"path": str(HERE)}}).execute()
        ok = True
    except Exception:
        err.write_text(traceback.format_exc())
        ok = False
    text = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                text.append(o.get("text", ""))
    (log_dir / f"{tissue}.txt").write_text("".join(text))
    if ok and err.exists():
        err.unlink()
    return tissue, ok


def contact_pdf(tissues):
    from PIL import Image
    pages = [OUT_ROOT / t / f"{t}__SPP1-CD44_wholeSection__slide.png" for t in sorted(tissues, key=sort_key)]
    imgs = [Image.open(p).convert("RGB") for p in pages if p.exists()]
    if imgs:
        out = OUT_ROOT / "hotspots_allSections.pdf"
        imgs[0].save(out, save_all=True, append_images=imgs[1:], resolution=220)
        print(f"wrote {out} ({len(imgs)} pages)")


if __name__ == "__main__":
    tissues = sys.argv[1:] or all_tissues()
    (OUT_ROOT / "_logs").mkdir(parents=True, exist_ok=True)
    print(f"{len(tissues)} sections -> {OUT_ROOT}", flush=True)
    failed = []
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for f in as_completed([ex.submit(run_one, t) for t in tissues]):
            t, ok = f.result()
            print(f"{'ok  ' if ok else 'FAIL'} {t}", flush=True)
            if not ok:
                failed.append(t)
    contact_pdf(all_tissues())
    print("failed:", failed or "none")
