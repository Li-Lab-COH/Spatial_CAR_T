# %% [markdown]
# # 00 - Data, annotation and detection QC
#
# Stage 00 of the spatial validation pipeline (`rtAdvantage/spatialValidation`).
# Everything downstream reads the compact cell table written here, not the 7 GB zarr store.
#
# **Coordinates.** `obsm['spatial']` is full-resolution pixels; one full-res pixel is 0.34 um.
# **um = px x 0.34, with NO hires scale.** The `px x hires_scale x 0.34` convention in
# `spp1Analysis/02-08` understates distance 4.2-5x and varies by slide (see `rtAdvantage/04`).
# Section 3 re-checks this against nearest-neighbour cell spacing.
#
# **Matrices.** `X` is log-normalised (non-integer, max ~7.5). `layers['counts']` is the raw
# integer count matrix. Detection and UMI come from `counts`; module scores use `X`.
#
# Outputs under `results/rt_advantage/spatial_validation/`:
# `qc/cell_table.parquet`, `qc/sample_manifest.csv`, `qc/gene_detection_by_section.csv`,
# `qc/gene_detection_by_celltype.csv`, `qc/module_coverage.csv`, `_state/00_done.json`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json, time
from pathlib import Path
import numpy as np, pandas as pd, zarr
from sklearn.neighbors import NearestNeighbors

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
ZARR = (PROJ/"data/zarr/fullDataset/processing_Zarr/1_C2l_annotated_CC" if PROJ is _HPC
        else PROJ/"data/zarrFiles/1_C2l_annotations_400")
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, STATE = OUT/"qc", OUT/"_state"
for d in (QC, STATE): d.mkdir(parents=True, exist_ok=True)

MICRONS_PER_PIXEL = 0.34      # one FULL-RES pixel. NO hires scale.
CHUNK = 250_000               # rows per pass over the count matrix
TILE_UM = 50.0                # tile size used for the tissue-area estimate

MODULES = {
    "MHCII":      ["H2-Aa", "H2-Ab1", "H2-Eb1", "Cd74", "Ciita"],
    "Cytotoxic":  ["Gzma", "Gzmb", "Prf1", "Nkg7", "Ccl5"],
    "IFN":        ["Gbp2", "Irf1", "Stat1", "Isg15", "Ifit1", "Ifit3", "Cxcl9", "Cxcl10"],
    "SPP1_TREM2": ["Spp1", "Trem2", "Apoe"],
}
ADENOSINE = ["Nt5e", "Entpd1", "Cd38", "Enpp1"]        # analysed separately, never as one score
RECEPTORS = ["Adora2a", "Adora2b"]
EXTRA = ["Arg1", "Mrc1", "Itgax", "Fn1", "Ptprc", "Foxp3", "Cd8a", "Ncr1", "Mki67"]
TARGETS = sorted({g for gl in MODULES.values() for g in gl} | set(ADENOSINE) | set(RECEPTORS) | set(EXTRA))
print(f"PROJ = {PROJ}\nZARR = {ZARR}\nOUT  = {OUT}\n{len(TARGETS)} target genes")

# %% [markdown]
# ## 1. obs, design and coordinates

# %%
t0 = time.time()
g = zarr.open_group(str(ZARR/"tables/segmentation_counts"), mode="r")
OBS_COLS = ["tissue", "condition", "treatment", "mouse", "tumor_loc", "sample", "replicate_num",
            "c2l_consolidated", "c2l_strict", "c2l_permissive", "c2l_argmax", "c2l_runnerup", "region", "TMA"]
have = [c for c in OBS_COLS if c in list(g["obs"].keys())]
def read_obs(col):
    """obs columns are a mix of plain string arrays and categorical groups (codes+categories).
    zarr v3 hands back StringDType, which pandas will not take without an explicit cast."""
    node = g["obs"][col]
    if isinstance(node, zarr.Group):
        cats = np.asarray(node["categories"][:]).astype(object)
        return pd.Categorical.from_codes(np.asarray(node["codes"][:]), cats)
    return np.asarray(node[:]).astype(object)


cells = pd.DataFrame({c: read_obs(c) for c in have})
n_obs = len(cells)
XY = np.asarray(g["obsm"]["spatial"][:], dtype=float) * MICRONS_PER_PIXEL
cells["x_um"], cells["y_um"] = XY[:, 0], XY[:, 1]
print(f"{n_obs:,} cells x {len(have)} obs columns in {time.time() - t0:.0f}s")
print("\nsection -> design (first rows):")
print(cells.groupby("tissue", observed=True)[["condition", "tumor_loc", "mouse", "replicate_num"]]
      .first().head(8).to_string())
print("\nconditions:", sorted(cells.condition.unique()))
print("tumor_loc :", sorted(cells.tumor_loc.unique()))
print(f"sections  : {cells.tissue.nunique()}")

# %% [markdown]
# ## 2. Target-gene counts and total UMI
#
# One streaming pass over `layers['counts']` (raw integers). ~1.8e9 non-zeros.

# %%
var_names = np.asarray(g["var"]["_index"][:]).astype(object)
gi = {name: i for i, name in enumerate(var_names)}
found = [t for t in TARGETS if t in gi]
missing = [t for t in TARGETS if t not in gi]
print(f"{len(found)}/{len(TARGETS)} target genes present in var")
if missing: print(f"MISSING from the reference: {missing}")

C = g["layers"]["counts"]
indptr = np.asarray(C["indptr"][:])
data_z, idx_z = C["data"], C["indices"]
cols = np.array([gi[t] for t in found])
lookup = np.full(len(var_names), -1, dtype=np.int32)
lookup[cols] = np.arange(len(cols))

G = np.zeros((n_obs, len(found)), dtype=np.float32)
umi = np.zeros(n_obs, dtype=np.float64)
ngene = np.zeros(n_obs, dtype=np.int32)
t0 = time.time()
for s in range(0, n_obs, CHUNK):
    e = min(s + CHUNK, n_obs)
    lo, hi = int(indptr[s]), int(indptr[e])
    d = np.asarray(data_z[lo:hi], dtype=np.float32)
    ix = np.asarray(idx_z[lo:hi])
    counts_per_row = np.diff(indptr[s:e + 1])
    rows = np.repeat(np.arange(s, e), counts_per_row)
    np.add.at(umi, rows, d)
    ngene[s:e] = counts_per_row
    j = lookup[ix]
    keep = j >= 0
    if keep.any():
        np.add.at(G, (rows[keep], j[keep]), d[keep])
    print(f"  rows {e:>9,}/{n_obs:,}  {time.time() - t0:>6.0f}s", flush=True)
for k, name in enumerate(found):
    cells[name] = G[:, k]
cells["total_umi"] = umi
cells["n_genes"] = ngene
print(f"\ncount pass: {time.time() - t0:.0f}s | median UMI/cell {np.median(umi):.0f} "
      f"(IQR {np.percentile(umi, 25):.0f}-{np.percentile(umi, 75):.0f}), "
      f"median genes/cell {int(np.median(ngene))}")

# %% [markdown]
# ## 3. Coordinate sanity check
#
# If um = px x 0.34 is correct, median nearest-neighbour spacing is cell-sized (~5-12 um).
# A 4-5x smaller value would mean a hires scale had been wrongly applied.

# %%
rows = []
for t, d in cells.groupby("tissue", observed=True):
    xy = d[["x_um", "y_um"]].to_numpy()
    nn = NearestNeighbors(n_neighbors=2).fit(xy)
    dist, _ = nn.kneighbors(xy)
    tiles = np.unique(np.floor(xy / TILE_UM).astype(np.int64), axis=0)
    rows.append(dict(tissue=t, n_cells=len(d), median_nn_um=float(np.median(dist[:, 1])),
                     span_x_mm=float(np.ptp(xy[:, 0]) / 1000), span_y_mm=float(np.ptp(xy[:, 1]) / 1000),
                     area_mm2=float(len(tiles) * TILE_UM ** 2 / 1e6), n_tiles50=int(len(tiles))))
NN = pd.DataFrame(rows).sort_values("tissue")
NN["density_cells_per_mm2"] = NN.n_cells / NN.area_mm2
print(NN.round(2).to_string(index=False))
scale_ok = bool(NN.median_nn_um.between(3, 20).all())
print(f"\n[scale] median NN spacing {NN.median_nn_um.min():.1f}-{NN.median_nn_um.max():.1f} um -> "
      f"{'cell-sized: distances are physical' if scale_ok else 'OUT OF RANGE - CHECK SCALE'}")

# %% [markdown]
# ## 4. Sample manifest
#
# One row per tissue section. Density is per mm2 of occupied 50 um tiles, which is the
# denominator stage 01 uses; compositional percentages alone cannot distinguish a real
# depletion from another population expanding.

# %%
MAN = (cells.groupby("tissue", observed=True)
       .agg(condition=("condition", "first"), treatment=("treatment", "first"),
            tumor_loc=("tumor_loc", "first"), mouse=("mouse", "first"),
            replicate_num=("replicate_num", "first"), sample=("sample", "first"),
            n_cells=("tissue", "size"), median_umi=("total_umi", "median"),
            median_genes=("n_genes", "median"))
       .reset_index().merge(NN.drop(columns=["n_cells"]), on="tissue"))
MAN["car"] = MAN.condition.map({"CyPSCA": "PSCA", "RTCyPSCA": "PSCA",
                                "CyT72": "TAG72", "RTCyT72": "TAG72", "NoTx": "none"})
MAN["rt"] = MAN.condition.isin(["RTCyPSCA", "RTCyT72"])
# `mouse` is per-section, so Tu1/Tu2 pairing runs through replicate_num, not `mouse`.
MAN["animal"] = MAN.condition.astype(str) + "_m" + MAN.replicate_num.astype(str)
MAN = MAN.sort_values(["condition", "tumor_loc", "tissue"])
MAN.to_csv(QC/"sample_manifest.csv", index=False)
print(MAN[["tissue", "condition", "car", "rt", "tumor_loc", "mouse", "n_cells",
           "median_umi", "area_mm2", "density_cells_per_mm2"]].round(1).to_string(index=False))
print("\nsections per condition x site:")
print(pd.crosstab(MAN.condition, MAN.tumor_loc).to_string())

# %% [markdown]
# ## 5. Annotation vocabulary and confidence
#
# c2l gives several label columns. `c2l_consolidated` is the working label; `c2l_strict` is the
# high-confidence subset. Stage 01 reports both so a composition claim can be checked against
# annotation confidence.

# %%
LABEL_COLS = [c for c in ["c2l_consolidated", "c2l_strict", "c2l_permissive", "c2l_argmax"] if c in cells]
for c in LABEL_COLS:
    vc = cells[c].value_counts()
    na = cells[c].isin(["nan", "None", "", "Unassigned", "unassigned"]).sum()
    print(f"\n{c}: {vc.shape[0]} levels, {na:,} unassigned-like ({100 * na / n_obs:.1f}%)")
    print(vc.head(25).to_string())
AGREE = (cells.c2l_consolidated == cells.c2l_strict).mean() if "c2l_strict" in cells else np.nan
print(f"\nconsolidated == strict in {100 * AGREE:.1f}% of cells")

# %% [markdown]
# ## 6. Gene detection
#
# The go/no-go gate. At this depth a zero is not biological absence, so a gene detected in only
# a few percent of the relevant cells cannot carry a single-gene spatial claim.

# %%
det_rows = []
for t, d in cells.groupby("tissue", observed=True):
    for gene in found:
        v = d[gene].to_numpy()
        det_rows.append(dict(tissue=t, gene=gene, n_cells=len(d), n_pos=int((v > 0).sum()),
                             pct_pos=float(100 * (v > 0).mean()), mean_count=float(v.mean())))
DET = pd.DataFrame(det_rows)
DET.to_csv(QC/"gene_detection_by_section.csv", index=False)
PIV = DET.pivot_table(index="gene", values="pct_pos", aggfunc=["min", "median", "max"]).round(2)
PIV.columns = ["min_pct", "median_pct", "max_pct"]
PIV = PIV.sort_values("median_pct", ascending=False)
print("detection across sections (% of all cells positive):")
print(PIV.to_string())

# %%
MAC_LIKE = [l for l in cells.c2l_consolidated.unique()
            if any(k in l.lower() for k in ["mac", "mono", "tam", "myeloid"])]
LYM_LIKE = [l for l in cells.c2l_consolidated.unique()
            if any(k in l.lower() for k in ["nk", "cd8", "t_cell", "treg", "cd4", "nkt", "lymph"])]
print("macrophage-like labels:", MAC_LIKE)
print("lymphoid-like labels  :", LYM_LIKE)
ct_rows = []
for ct, d in cells.groupby("c2l_consolidated", observed=True):
    if len(d) < 200: continue
    for gene in found:
        ct_rows.append(dict(cell_type=ct, gene=gene, n_cells=len(d),
                            pct_pos=float(100 * (d[gene] > 0).mean()), mean_count=float(d[gene].mean())))
CTD = pd.DataFrame(ct_rows)
CTD.to_csv(QC/"gene_detection_by_celltype.csv", index=False)
KEY = ADENOSINE + RECEPTORS + ["Spp1", "Trem2", "H2-Ab1", "Cd74", "Gzma", "Gzmb", "Nkg7"]
print("\n% of cells detecting each key gene, by cell type:")
print(CTD[CTD.gene.isin(KEY)].pivot(index="cell_type", columns="gene", values="pct_pos")
      .reindex(columns=[k for k in KEY if k in found]).round(1).to_string())

# %% [markdown]
# ## 7. Module coverage
#
# A module score is only trustworthy if enough of its genes are actually measurable.

# %%
cov_rows = []
for name, genes in MODULES.items():
    present = [x for x in genes if x in found]
    for t, d in cells.groupby("tissue", observed=True):
        usable = [x for x in present if (d[x] > 0).mean() >= 0.01]
        cov_rows.append(dict(module=name, tissue=t, n_genes=len(genes), n_present=len(present),
                             n_usable=len(usable), usable=";".join(usable)))
COV = pd.DataFrame(cov_rows)
COV.to_csv(QC/"module_coverage.csv", index=False)
print(COV.groupby("module").agg(n_genes=("n_genes", "first"), n_present=("n_present", "first"),
                                min_usable=("n_usable", "min"), median_usable=("n_usable", "median"),
                                max_usable=("n_usable", "max")).to_string())

# %% [markdown]
# ## 8. Save the cell table and the resume manifest

# %%
for c in cells.columns:
    if cells[c].dtype == object: cells[c] = cells[c].astype("category")
cells.to_parquet(QC/"cell_table.parquet", index=False)
size_mb = (QC/"cell_table.parquet").stat().st_size / 1e6

GATE = PIV.assign(gate=np.where(PIV.median_pct >= 5, "single-gene ok",
                   np.where(PIV.median_pct >= 1, "module/tile only", "do not use alone")))
GATE.to_csv(QC/"gene_gates.csv")

state = dict(stage="00", status="done", n_cells=int(n_obs), n_sections=int(cells.tissue.nunique()),
             microns_per_pixel=MICRONS_PER_PIXEL, scale_check_passed=scale_ok,
             median_umi=float(np.median(umi)), genes_found=found, genes_missing=missing,
             modules=MODULES, adenosine=ADENOSINE, receptors=RECEPTORS,
             cell_table=str(QC/"cell_table.parquet"), cell_table_mb=round(size_mb, 1),
             label_cols=LABEL_COLS, mac_like=MAC_LIKE, lym_like=LYM_LIKE,
             single_gene_ok=GATE.index[GATE.gate == "single-gene ok"].tolist(),
             module_only=GATE.index[GATE.gate == "module/tile only"].tolist(),
             do_not_use=GATE.index[GATE.gate == "do not use alone"].tolist())
(STATE/"00_done.json").write_text(json.dumps(state, indent=2))

print("=" * 90)
print("SUMMARY - report these back")
print("=" * 90)
print(f"cells {n_obs:,} | sections {cells.tissue.nunique()} | median UMI {np.median(umi):.0f} | "
      f"median genes {int(np.median(ngene))}")
print(f"scale: um = px x {MICRONS_PER_PIXEL}, NN spacing {NN.median_nn_um.min():.1f}-"
      f"{NN.median_nn_um.max():.1f} um -> {'PASS' if scale_ok else 'FAIL'}")
print(f"tissue area {MAN.area_mm2.min():.1f}-{MAN.area_mm2.max():.1f} mm2; "
      f"density {MAN.density_cells_per_mm2.min():.0f}-{MAN.density_cells_per_mm2.max():.0f} cells/mm2")
print(f"\ngene gates (median % of cells detecting):")
for lab in ["single-gene ok", "module/tile only", "do not use alone"]:
    sel = GATE.index[GATE.gate == lab].tolist()
    print(f"  {lab:18s} ({len(sel)}): {', '.join(sel) if sel else '-'}")
print(f"\ncell table -> {QC/'cell_table.parquet'} ({size_mb:.0f} MB)")
print(f"state      -> {STATE/'00_done.json'}")
print("=" * 90)
