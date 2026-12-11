# %% [markdown]
# # 00 - Chemokine panel, chemokine-free IFN-gamma score, design table
#
# Everything downstream reads the small tables written here, never the 7 GB zarr.
#
# **Three things this stage settles**
#
# 1. **Which chemokines and receptors this assay can see.** `Cx3cr1` and `Cxcl11` are not in the
#    spatial gene list at all, so CX3CL1 -> CX3CR1 and the CXCL11 arm of CXCR3 cannot be tested.
# 2. **An IFN-gamma score that does not contain the answer.** `HALLMARK_INTERFERON_GAMMA_RESPONSE`
#    includes `Ccl5, Ccl7, Cxcl9, Cxcl10, Cxcl11, Xcl1` and the receptor `Cmklr1`. Asking "which
#    chemokines are enriched in IFN-gamma hot zones" with that score is circular, so every
#    chemokine ligand and receptor is removed before scoring (`IFNg_noChem`).
# 3. **The unit of replication.** `RTCyPSCA_1_2` and `RTCyPSCA_1_5` are two sections of one mouse,
#    so RT+PSCA at Tu1 is n = 3 animals, not 4. The `animal` column written here is the corrected one.
#
# Scoring is `sc.tl.score_genes` (Tirosh et al., Science 2016), streamed because the matrix does not
# fit in memory, and checked here against scanpy itself and against the project's existing score.
#
# Outputs: `results/chemokine_communication/cache/` -> `cells.parquet`, `panel_counts.npz`,
# `panel_genes.csv`, `design.csv`, `score_validation.csv`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json, re, time
from pathlib import Path
import numpy as np, pandas as pd, zarr
import scipy.sparse as sp

PROJ = Path("/Users/janzules/Roselab/Spatial/CAR_T")
ZARR = PROJ/"data/zarrFiles/1_C2l_annotations_400"
GMT_DIR = PROJ/"data/references/pathways"
QC = PROJ/"results/rt_advantage/spatial_validation/qc"          # existing project tables (read only)
OUT = PROJ/"results/chemokine_communication"; CACHE = OUT/"cache"; STATE = OUT/"_state"
for d in (CACHE, STATE): d.mkdir(parents=True, exist_ok=True)
CHUNK, CTRL_SIZE, N_BINS, SEED = 150_000, 50, 25, 0             # scanpy's score_genes defaults

CHEM_LIG = re.compile(r"^(Ccl\d+[a-z]*\d*|Cxcl\d+|Cx3cl\d+|Xcl\d+|Ppbp|Pf4)$")
CHEM_REC = re.compile(r"^(Ccr\d+[a-z]*\d*|Cxcr\d+|Cx3cr1|Xcr1|Ackr\d|Ccrl2|Cmklr1)$")
is_chem = lambda g: bool(CHEM_LIG.match(g) or CHEM_REC.match(g))

# Context genes: used to check that a zone or a receptor signal is what it claims to be. None of
# them defines a zone.
CONTEXT = {
    "IFNg axis": ["Ifng", "Ifngr1", "Ifngr2", "Stat1", "Irf1", "Gbp2", "Gbp5", "Cd274", "Isg15"],
    "T cell": ["Cd3d", "Cd3e", "Cd3g", "Cd8a", "Cd8b1", "Cd4", "Trac", "Trbc1", "Trbc2", "Foxp3", "Il2ra", "Ctla4"],
    "NK / cytotoxic": ["Ncr1", "Klrb1c", "Klrk1", "Nkg7", "Gzma", "Gzmb", "Prf1"],
    "myeloid": ["Adgre1", "C1qa", "Csf1r", "Cd68", "Itgam", "Lyz2", "Spp1", "Trem2", "Apoe", "Arg1", "Mrc1", "Plac8", "Vcan"],
    "neutrophil": ["S100a8", "S100a9", "Retnlg", "Csf3r"],
    "dendritic": ["Flt3", "Itgax", "Clec9a", "Cd209a", "Fscn1"],
    "stroma": ["Col1a1", "Col3a1", "Pdgfra", "Pdgfrb", "Pecam1", "Cdh5", "Vwf"],
    "tumor": ["Epcam", "Krt8", "Krt18", "Psca", "Mki67"],
    "B": ["Cd79a", "Ms4a1"],
}

# %% [markdown]
# ## 1. Genes and cells

# %%
g = zarr.open_group(str(ZARR/"tables/segmentation_counts"), mode="r")
var = pd.Index(np.asarray(g["var"]["_index"][:]).astype(object).astype(str))
gidx = {x: i for i, x in enumerate(var)}; n_var = len(var)

def read_obs(col):
    node = g["obs"][col]
    if isinstance(node, zarr.Group):
        cats = np.asarray(node["categories"][:]).astype(object)
        return pd.Series(cats[np.asarray(node["codes"][:])]).astype(str)
    return pd.Series(np.asarray(node[:]).astype(object)).astype(str)

cells = pd.DataFrame({c: read_obs(c) for c in
                      ["tissue", "condition", "tumor_loc", "mouse", "TMA", "cell_id", "c2l_consolidated", "c2l_strict"]})
n_obs = len(cells)
xy = np.asarray(g["obsm"]["spatial"][:], dtype=float) * 0.34     # full-res px -> um. NO hires scale.
cells["x_um"], cells["y_um"] = xy[:, 0], xy[:, 1]
# two sections of one mouse (manifest mouse ids RTCyPSCA_1_2_1 / RTCyPSCA_1_2_2)
cells["animal"] = cells.mouse.str.replace(r"_1_2_[12]$", "_1_2", regex=True)
print(f"{n_obs:,} cells x {n_var:,} genes")

ligands = sorted(x for x in var if CHEM_LIG.match(x)); receptors = sorted(x for x in var if CHEM_REC.match(x))
context = [x for v in CONTEXT.values() for x in v if x in gidx]
panel = list(dict.fromkeys(ligands + receptors + context))
print(f"{len(ligands)} chemokine ligands, {len(receptors)} receptors, {len(context)} context genes")
print("not in the spatial gene list:", [x for x in ["Cx3cr1", "Cxcl11", "Ccl21b", "Ccl27a"] if x not in gidx])

# %% [markdown]
# ## 2. IFN-gamma sets, with and without the chemokine system
#
# `IFNg_noChem` is the score every hot zone is built from. `IFNg_panel_noChem` is the single-cell
# panel (`Gbp2, Gbp5, Irf1, Stat1`; `Cxcl9` dropped for the same reason) and is only a cross-check,
# following the project rule that a custom panel never appears without its published counterpart.

# %%
def read_gmt(p):
    return {f[0]: [x for x in f[2:] if x] for f in (l.split("\t") for l in Path(p).read_text().splitlines()) if len(f) > 2}
GMT = {}
for f in sorted(GMT_DIR.glob("*.gmt")): GMT.update(read_gmt(f))
HALL = [x for x in GMT["HALLMARK_INTERFERON_GAMMA_RESPONSE"] if x in gidx]
dropped = [x for x in GMT["HALLMARK_INTERFERON_GAMMA_RESPONSE"] if is_chem(x)]
SETS = {"IFNg_hallmark": HALL,
        "IFNg_noChem": [x for x in HALL if not is_chem(x)],
        "IFNg_panel_noChem": ["Gbp2", "Gbp5", "Irf1", "Stat1"]}
print("Hallmark IFN-gamma genes removed because they are chemokines or chemokine receptors:", dropped)
print({k: len(v) for k, v in SETS.items()})

obs_avg = pd.read_csv(QC/"gene_means.csv").set_index("gene").mean_lognorm.reindex(var)
def pick_controls(gene_list, avg, ctrl_size=CTRL_SIZE, n_bins=N_BINS, seed=SEED):
    """scanpy.tools._score_genes, ctrl_as_ref=True."""
    avg = avg[np.isfinite(avg)]
    cut = avg.rank(method="min") // int(np.round(len(avg) / (n_bins - 1)))
    np.random.seed(seed); ctrl = pd.Index([], dtype=object)
    for c in np.unique(cut.loc[gene_list]):
        r = cut[cut == c].index
        if ctrl_size < len(r): r = r.to_series().sample(ctrl_size).index
        ctrl = ctrl.union(r.difference(pd.Index(gene_list)))
    return list(ctrl)
CTRL = {k: pick_controls(v, obs_avg) for k, v in SETS.items()}

# %% [markdown]
# ## 3. One pass over `X` for the scores, one over `counts` for the panel and total UMI

# %%
X = g["X"]; ip = np.asarray(X["indptr"][:], dtype=np.int64)
W = {k: np.zeros(n_var) for k in SETS}
for k in SETS:
    W[k][[gidx[x] for x in SETS[k]]] += 1 / len(SETS[k]); W[k][[gidx[x] for x in CTRL[k]]] -= 1 / len(CTRL[k])
S = {k: np.zeros(n_obs, np.float32) for k in SETS}; t0 = time.time()
for s in range(0, n_obs, CHUNK):
    e = min(s + CHUNK, n_obs); lo, hi = ip[s], ip[e]
    M = sp.csr_matrix((np.asarray(X["data"][lo:hi], dtype=np.float64), np.asarray(X["indices"][lo:hi]), ip[s:e+1] - lo), shape=(e - s, n_var))
    for k in SETS: S[k][s:e] = M @ W[k]
print(f"scores done in {time.time()-t0:.0f}s", flush=True)

C = g["layers"]["counts"]; cp = np.asarray(C["indptr"][:], dtype=np.int64)
cols = np.array([gidx[x] for x in panel]); blocks = []; umi = np.zeros(n_obs); ng = np.zeros(n_obs, np.int32); t0 = time.time()
for s in range(0, n_obs, CHUNK):
    e = min(s + CHUNK, n_obs); lo, hi = cp[s], cp[e]
    M = sp.csr_matrix((np.asarray(C["data"][lo:hi], dtype=np.float32), np.asarray(C["indices"][lo:hi]), cp[s:e+1] - lo), shape=(e - s, n_var))
    umi[s:e] = np.asarray(M.sum(1)).ravel(); ng[s:e] = np.diff(M.indptr); blocks.append(M[:, cols].tocsr())
P = sp.vstack(blocks).tocsr(); P.eliminate_zeros()
print(f"counts done in {time.time()-t0:.0f}s | panel {P.shape}, {P.nnz:,} non-zeros", flush=True)
cells["total_umi"], cells["n_genes"] = umi, ng
for k in SETS: cells[k] = S[k]

# %% [markdown]
# ## 4. Checks: same rows as the project tables, same score as scanpy

# %%
ref = pd.read_parquet(QC/"cell_scores.parquet", columns=["tissue", "x_um", "y_um", "total_umi", "IFNg_msigdb", "g_Cxcl9"])
assert (ref.tissue.astype(str).values == cells.tissue.values).all() and np.allclose(ref.x_um, cells.x_um)
assert np.allclose(ref.total_umi, cells.total_umi)
lognorm = np.log1p(1e4 * np.asarray(P[:, panel.index("Cxcl9")].todense()).ravel() / np.maximum(umi, 1))
print("log1p(CP10k) from counts vs stored X, Cxcl9: max |diff| =", float(np.abs(lognorm - ref.g_Cxcl9).max()))
print("full Hallmark score vs project's IFNg_msigdb: max |diff| =", float(np.abs(ref.IFNg_msigdb - cells.IFNg_hallmark).max()))

import scanpy as sc, anndata as ad
starts = np.linspace(0, n_obs - 20_000, 6).astype(int); parts = []
for s0 in starts:
    lo, hi = ip[s0], ip[s0 + 20_000]
    parts.append(sp.csr_matrix((np.asarray(X["data"][lo:hi], dtype=np.float32), np.asarray(X["indices"][lo:hi]), ip[s0:s0+20_001] - lo), shape=(20_000, n_var)))
A = ad.AnnData(X=sp.vstack(parts).tocsr(), var=pd.DataFrame(index=var)); sub_avg = pd.Series(np.asarray(A.X.mean(0)).ravel(), index=var)
rows = []
for k, gl in SETS.items():
    sc.tl.score_genes(A, gl, score_name=k, ctrl_size=CTRL_SIZE, n_bins=N_BINS, random_state=SEED)
    cl = pick_controls(gl, sub_avg)
    mine = np.asarray(A.X[:, [gidx[x] for x in gl]].mean(1)).ravel() - np.asarray(A.X[:, [gidx[x] for x in cl]].mean(1)).ravel()
    rows.append(dict(score=k, n_genes=len(gl), max_abs_diff=float(np.abs(mine - A.obs[k]).max()), pearson_r=float(np.corrcoef(mine, A.obs[k])[0, 1])))
VAL = pd.DataFrame(rows); VAL.to_csv(CACHE/"score_validation.csv", index=False); print(VAL.to_string(index=False))

# %% [markdown]
# ## 5. Save

# %%
cells.to_parquet(CACHE/"cells.parquet", index=False)
sp.save_npz(CACHE/"panel_counts.npz", P)
det = np.asarray((P > 0).mean(0)).ravel()
cls = ["ligand" if CHEM_LIG.match(x) else "receptor" if CHEM_REC.match(x) else "context" for x in panel]
pd.DataFrame(dict(gene=panel, cls=cls, detect_pct=100 * det)).to_csv(CACHE/"panel_genes.csv", index=False)
D = cells.groupby("tissue").agg(condition=("condition", "first"), tumor_loc=("tumor_loc", "first"), animal=("animal", "first"),
                                TMA=("TMA", "first"), n_cells=("tissue", "size"), median_umi=("total_umi", "median")).reset_index()
D["car"] = D.condition.map(lambda c: "PSCA" if "PSCA" in c else "TAG72" if "T72" in c else "none"); D["rt"] = D.condition.str.startswith("RT")
D.to_csv(CACHE/"design.csv", index=False)
json.dump(SETS, open(CACHE/"ifng_sets.json", "w"), indent=0)
print(D.groupby(["condition", "tumor_loc"]).agg(sections=("tissue", "size"), animals=("animal", "nunique")).T.to_string())
json.dump(dict(stage="00", n_cells=n_obs, panel=len(panel), hallmark_dropped=dropped), open(STATE/"00_done.json", "w"), indent=1)
print("STAGE 00 DONE")
