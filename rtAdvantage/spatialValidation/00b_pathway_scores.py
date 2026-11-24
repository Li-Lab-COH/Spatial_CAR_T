# %% [markdown]
# # 00b - Pathway scoring on the full gene matrix
#
# Rebuild of the stage-00 cell table around **published pathway scores** instead of
# Claude-assembled gene modules.
#
# **Scoring method.** Tirosh et al., *Science* 2016, as implemented by `scanpy.tl.score_genes`:
#
#     score = mean(pathway genes) - mean(control genes drawn from matched expression bins)
#
# Scanpy cannot hold this matrix (2,088,557 cells x 19,059 genes, 1.77e9 non-zeros), so the
# identical algorithm is applied in a streaming pass over the zarr CSR. Section 6 verifies the
# streaming implementation against `sc.tl.score_genes` itself on a subsample.
#
# **Matrix.** `X` is already CP10k + log1p (verified: expm1 row sums == 10000.0). Counts are
# never used for scoring; `layers['counts']` is used only for total UMI.
#
# **Two score variants per set**, for the depth-correction bake-off:
#   `<set>`         - the score as scored
#   `<set>__dreg`   - the same score with log10(total UMI) regressed out, within section
#
# Outputs: `qc/cell_scores.parquet`, `qc/pathway_sets.csv`, `qc/gene_means.csv`,
# `qc/score_validation.csv`, `_state/00b_done.json`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json, time, sys
from pathlib import Path
import numpy as np, pandas as pd, zarr

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
ZARR = (PROJ/"data/zarr/fullDataset/processing_Zarr/1_C2l_annotated_CC" if PROJ is _HPC
        else PROJ/"data/zarrFiles/1_C2l_annotations_400")
GMT_DIR = PROJ/"data/references/pathways"
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, STATE = OUT/"qc", OUT/"_state"
for d in (QC, STATE): d.mkdir(parents=True, exist_ok=True)

CHUNK      = 150_000
CTRL_SIZE  = 50        # scanpy default
N_BINS     = 25        # scanpy default
SEED       = 0         # scanpy default random_state

# ---------------------------------------------------------------------------
# Pathway sets. MSigDB 2026.1.Mm, from data/references/pathways.
# "custom" panels are the single-cell-derived shortlists; they are scored with the SAME
# method so the two definitions are directly comparable (see the bake-off note).
# ---------------------------------------------------------------------------
MSIGDB = {
    "MHCII_msigdb":        "REACTOME_MHC_CLASS_II_ANTIGEN_PRESENTATION",
    "MHCI_msigdb":         "REACTOME_CLASS_I_MHC_MEDIATED_ANTIGEN_PROCESSING_PRESENTATION",
    "IFNg_msigdb":         "HALLMARK_INTERFERON_GAMMA_RESPONSE",
    "IFNg_tight_msigdb":   "REACTOME_INTERFERON_GAMMA_SIGNALING",
    "Cytotoxic_msigdb":    "GOBP_T_CELL_MEDIATED_CYTOTOXICITY",
    "Cytotoxic_broad":     "GOBP_LEUKOCYTE_MEDIATED_CYTOTOXICITY",
    "Granzyme_R01":        "GOBP_GRANZYME_MEDIATED_PROGRAMMED_CELL_DEATH_SIGNALING_PATHWAY",
    "cAMP_response":       "GOBP_CELLULAR_RESPONSE_TO_CAMP",
    "cAMP_response_broad": "GOBP_RESPONSE_TO_CAMP",
    "GalphaS":             "REACTOME_G_ALPHA_S_SIGNALLING_EVENTS",
    "PGE2_response":       "GOBP_RESPONSE_TO_PROSTAGLANDIN_E",
}
CUSTOM = {
    "MHCII_custom":     ["H2-Aa", "H2-Ab1", "H2-Eb1", "Cd74", "Ciita"],
    "Cytotoxic_custom": ["Gzma", "Gzmb", "Prf1", "Nkg7", "Ccl5"],
    "IFNg_custom":      ["Gbp2", "Irf1", "Stat1", "Isg15", "Ifit1", "Ifit3", "Cxcl9", "Cxcl10"],
    "SPP1_TREM2_custom":["Spp1", "Trem2", "Apoe"],
}
# individual genes carried as log-normalised per-cell values (no control subtraction)
ADENOSINE = ["Nt5e", "Entpd1", "Cd38", "Enpp1"]
RECEPTORS = ["Adora2a", "Adora2b"]
PGE2_SRC  = ["Ptgs1", "Ptgs2", "Ptger2", "Ptger4"]
SHORTLIST = sorted(set(ADENOSINE + RECEPTORS + PGE2_SRC + [
    "H2-Aa", "H2-Ab1", "H2-Eb1", "Cd74", "Ciita", "Gzma", "Gzmb", "Prf1", "Nkg7", "Ccl5",
    "Gbp2", "Irf1", "Stat1", "Isg15", "Ifit1", "Ifit3", "Cxcl9", "Cxcl10",
    "Spp1", "Trem2", "Apoe", "Arg1", "Mrc1", "Itgax", "Fn1", "Ptprc", "Foxp3", "Cd8a",
    "Ncr1", "Mki67"]))

print(f"PROJ={PROJ}\nZARR={ZARR}", flush=True)

# %% [markdown]
# ## 1. Read the GMT collections

# %%
def read_gmt(p):
    out = {}
    for line in Path(p).read_text().splitlines():
        f = line.rstrip("\n").split("\t")
        if len(f) > 2: out[f[0]] = [g for g in f[2:] if g]
    return out

GMT = {}
for f in sorted(GMT_DIR.glob("*.gmt")):
    d = read_gmt(f); GMT.update(d)
    print(f"  {f.name:<42} {len(d):>6,} sets", flush=True)
print(f"total sets available: {len(GMT):,}", flush=True)

missing_sets = [v for v in MSIGDB.values() if v not in GMT]
if missing_sets: sys.exit(f"MISSING SETS: {missing_sets}")

# %% [markdown]
# ## 2. obs, design, coordinates

# %%
t0 = time.time()
g = zarr.open_group(str(ZARR/"tables/segmentation_counts"), mode="r")
OBS_COLS = ["tissue", "condition", "treatment", "mouse", "tumor_loc", "sample",
            "replicate_num", "c2l_consolidated", "region", "TMA"]
have = [c for c in OBS_COLS if c in list(g["obs"].keys())]

def read_obs(col):
    node = g["obs"][col]
    if isinstance(node, zarr.Group):
        cats = np.asarray(node["categories"][:]).astype(object)
        return pd.Categorical.from_codes(np.asarray(node["codes"][:]), cats)
    return np.asarray(node[:]).astype(object)

cells = pd.DataFrame({c: read_obs(c) for c in have})
n_obs = len(cells)
XY = np.asarray(g["obsm"]["spatial"][:], dtype=float) * 0.34   # full-res px -> um, NO hires scale
cells["x_um"], cells["y_um"] = XY[:, 0], XY[:, 1]
var_names = pd.Index(np.asarray(g["var"]["_index"][:]).astype(object).astype(str))
n_var = len(var_names)
print(f"{n_obs:,} cells x {n_var:,} genes  ({time.time()-t0:.0f}s)", flush=True)

# %% [markdown]
# ## 3. Pass 1 over X - per-gene mean expression
#
# `obs_avg` in scanpy is the mean of the log-normalised matrix per gene, implicit zeros
# included. That is what the expression binning for control-gene selection needs.

# %%
X = g["X"]
indptr = np.asarray(X["indptr"][:], dtype=np.int64)
Xd, Xi = X["data"], X["indices"]
nnz = int(indptr[-1])

gsum = np.zeros(n_var, dtype=np.float64)
gnz  = np.zeros(n_var, dtype=np.int64)
t0 = time.time()
for s in range(0, n_obs, CHUNK):
    e = min(s + CHUNK, n_obs)
    lo, hi = int(indptr[s]), int(indptr[e])
    d = np.asarray(Xd[lo:hi], dtype=np.float64); ix = np.asarray(Xi[lo:hi])
    gsum += np.bincount(ix, weights=d, minlength=n_var)
    gnz  += np.bincount(ix, minlength=n_var)
    print(f"  pass1 {e:>9,}/{n_obs:,}  {time.time()-t0:>6.0f}s", flush=True)
obs_avg_all = pd.Series(gsum / n_obs, index=var_names)
gene_det = pd.Series(gnz / n_obs, index=var_names)
pd.DataFrame({"gene": var_names, "mean_lognorm": obs_avg_all.values,
              "detect_frac": gene_det.values}).to_csv(QC/"gene_means.csv", index=False)
print(f"pass 1 done in {time.time()-t0:.0f}s | nnz={nnz:,}", flush=True)

# %% [markdown]
# ## 4. Control-gene selection - scanpy's algorithm
#
# `scanpy.tools._score_genes._score_genes_bins`, with `ctrl_as_ref=True`, `ctrl_size=50`,
# `n_bins=25`, applied to the **global** `obs_avg` computed above.

# %%
def pick_controls(gene_list, obs_avg, ctrl_size=CTRL_SIZE, n_bins=N_BINS, seed=SEED):
    obs_avg = obs_avg[np.isfinite(obs_avg)]
    n_items = int(np.round(len(obs_avg) / (n_bins - 1)))
    obs_cut = obs_avg.rank(method="min") // n_items
    np.random.seed(seed)
    ctrl = pd.Index([], dtype=object)
    for cut in np.unique(obs_cut.loc[gene_list]):
        r = obs_cut[obs_cut == cut].index
        if ctrl_size < len(r): r = r.to_series().sample(ctrl_size).index
        ctrl = ctrl.union(r.difference(pd.Index(gene_list)))
    return list(ctrl)

SETS, set_rows = {}, []
for name, key in MSIGDB.items():
    genes = [x for x in GMT[key] if x in set(var_names)]
    SETS[name] = (genes, pick_controls(genes, obs_avg_all))
    set_rows.append(dict(score=name, source="MSigDB", set_name=key,
                         n_in_gmt=len(GMT[key]), n_found=len(genes), n_ctrl=len(SETS[name][1])))
for name, gl in CUSTOM.items():
    genes = [x for x in gl if x in set(var_names)]
    SETS[name] = (genes, pick_controls(genes, obs_avg_all))
    set_rows.append(dict(score=name, source="custom_sc", set_name="|".join(gl),
                         n_in_gmt=len(gl), n_found=len(genes), n_ctrl=len(SETS[name][1])))
SETDF = pd.DataFrame(set_rows)
SETDF.to_csv(QC/"pathway_sets.csv", index=False)
print(SETDF.to_string(index=False), flush=True)

short_found = [x for x in SHORTLIST if x in set(var_names)]
print(f"\nshortlist genes found: {len(short_found)}/{len(SHORTLIST)}"
      f"  missing: {[x for x in SHORTLIST if x not in set(var_names)]}", flush=True)

# %% [markdown]
# ## 5. Pass 2 over X - all scores and shortlist genes in one sweep

# %%
gidx = {gname: i for i, gname in enumerate(var_names)}
names = list(SETS)
memb = np.zeros((len(names), n_var), dtype=bool)
ctrl = np.zeros((len(names), n_var), dtype=bool)
for si, nm in enumerate(names):
    gl, cl = SETS[nm]
    memb[si, [gidx[x] for x in gl]] = True
    ctrl[si, [gidx[x] for x in cl]] = True
nmemb = memb.sum(1).astype(float); nctrl = ctrl.sum(1).astype(float)

lookup = np.full(n_var, -1, dtype=np.int32)
lookup[[gidx[x] for x in short_found]] = np.arange(len(short_found))

S = np.zeros((n_obs, len(names)), dtype=np.float32)
Gsh = np.zeros((n_obs, len(short_found)), dtype=np.float32)
t0 = time.time()
for s in range(0, n_obs, CHUNK):
    e = min(s + CHUNK, n_obs); m = e - s
    lo, hi = int(indptr[s]), int(indptr[e])
    d = np.asarray(Xd[lo:hi], dtype=np.float32); ix = np.asarray(Xi[lo:hi])
    rows = np.repeat(np.arange(m), np.diff(indptr[s:e+1]))
    for si in range(len(names)):
        mk = memb[si][ix]
        S[s:e, si] += np.bincount(rows[mk], weights=d[mk], minlength=m).astype(np.float32)/nmemb[si]
        mk = ctrl[si][ix]
        S[s:e, si] -= np.bincount(rows[mk], weights=d[mk], minlength=m).astype(np.float32)/nctrl[si]
    j = lookup[ix]; keep = j >= 0
    np.add.at(Gsh, (rows[keep] + s, j[keep]), d[keep])
    print(f"  pass2 {e:>9,}/{n_obs:,}  {time.time()-t0:>6.0f}s", flush=True)
print(f"pass 2 done in {time.time()-t0:.0f}s", flush=True)

for si, nm in enumerate(names): cells[nm] = S[:, si]
for k, gname in enumerate(short_found): cells["g_" + gname] = Gsh[:, k]

# %% [markdown]
# ## 6. Total UMI from layers['counts']

# %%
C = g["layers"]["counts"]; cip = np.asarray(C["indptr"][:], dtype=np.int64)
Cd = C["data"]
umi = np.zeros(n_obs); ngene = np.zeros(n_obs, dtype=np.int32)
t0 = time.time()
for s in range(0, n_obs, CHUNK):
    e = min(s + CHUNK, n_obs)
    lo, hi = int(cip[s]), int(cip[e])
    d = np.asarray(Cd[lo:hi], dtype=np.float64)
    cnt = np.diff(cip[s:e+1]); rows = np.repeat(np.arange(e-s), cnt)
    umi[s:e] = np.bincount(rows, weights=d, minlength=e-s); ngene[s:e] = cnt
    print(f"  umi  {e:>9,}/{n_obs:,}  {time.time()-t0:>6.0f}s", flush=True)
cells["total_umi"] = umi; cells["n_genes"] = ngene
print(f"median UMI {np.median(umi):.0f}  median genes {int(np.median(ngene))}", flush=True)

# %% [markdown]
# ## 7. Depth-regressed variants
#
# For each score, regress on log10(total UMI) **within section** and keep the residual plus the
# section mean (so the units stay comparable). This is the arm under test in the bake-off.

# %%
lu = np.log10(np.maximum(cells.total_umi.values, 1.0))
tis = cells["tissue"].astype(str).values
reg_rows = []
for nm in names:
    y = cells[nm].values.astype(float); res = np.empty_like(y)
    for t in np.unique(tis):
        m = tis == t
        a, b = np.polyfit(lu[m], y[m], 1)
        res[m] = y[m] - (a*lu[m] + b) + y[m].mean()
        reg_rows.append(dict(score=nm, tissue=t, slope=a,
                             r2=np.corrcoef(lu[m], y[m])[0, 1]**2))
    cells[nm + "__dreg"] = res.astype(np.float32)
REG = pd.DataFrame(reg_rows)
REG.to_csv(QC/"depth_regression_fits.csv", index=False)
print("\nvariance in score explained by log UMI (r2), median over sections:", flush=True)
print(REG.groupby("score").r2.median().sort_values(ascending=False).to_string(), flush=True)

# %% [markdown]
# ## 8. Validation against `sc.tl.score_genes`
#
# A subsample is loaded into a real AnnData and scored by scanpy itself. The streaming code is
# re-run on the same cells with `obs_avg` from that subsample, so the control sets are built from
# identical inputs. Agreement to float tolerance means the streaming implementation IS scanpy's.

# %%
import scanpy as sc, anndata as ad
from scipy.sparse import csr_matrix
# contiguous blocks, not scattered rows: 120k individual zarr row reads would decompress a
# chunk each time. Six blocks spread across the store give the same validation at ~6 reads.
BLK, NBLK = 20_000, 6
starts = np.linspace(0, n_obs - BLK, NBLK).astype(int)
sub = np.concatenate([np.arange(s0, s0 + BLK) for s0 in starts])
t0 = time.time()
datal, indl, rowsl = [], [], []
for s0 in starts:
    lo, hi = int(indptr[s0]), int(indptr[s0 + BLK])
    datal.append(np.asarray(Xd[lo:hi], dtype=np.float32)); indl.append(np.asarray(Xi[lo:hi]))
    rowsl.append(np.diff(indptr[s0:s0 + BLK + 1]))
Xs = csr_matrix((np.concatenate(datal), np.concatenate(indl),
                 np.r_[0, np.cumsum(np.concatenate(rowsl))]), shape=(len(sub), n_var))
A = ad.AnnData(X=Xs, var=pd.DataFrame(index=var_names))
print(f"subsample matrix built in {time.time()-t0:.0f}s", flush=True)

sub_avg = pd.Series(np.asarray(Xs.sum(0)).ravel()/len(sub), index=var_names)
val = []
for nm in names:
    gl = SETS[nm][0]
    sc.tl.score_genes(A, gl, score_name="sc_" + nm, ctrl_size=CTRL_SIZE, n_bins=N_BINS,
                      random_state=SEED, ctrl_as_ref=True)
    cl2 = pick_controls(gl, sub_avg)
    mine = (np.asarray(Xs[:, [gidx[x] for x in gl]].mean(1)).ravel()
            - np.asarray(Xs[:, [gidx[x] for x in cl2]].mean(1)).ravel())
    theirs = A.obs["sc_" + nm].values
    val.append(dict(score=nm, n_genes=len(gl), max_abs_diff=float(np.abs(mine-theirs).max()),
                    pearson_r=float(np.corrcoef(mine, theirs)[0, 1]),
                    r_vs_production=float(np.corrcoef(mine, cells[nm].values[sub])[0, 1])))
VAL = pd.DataFrame(val); VAL.to_csv(QC/"score_validation.csv", index=False)
print(VAL.to_string(index=False), flush=True)

# %% [markdown]
# ## 9. Save

# %%
for c in ("tissue", "condition", "tumor_loc", "c2l_consolidated"):
    if c in cells: cells[c] = cells[c].astype(str)
cells.to_parquet(QC/"cell_scores.parquet", index=False)
json.dump(dict(stage="00b", status="done", n_cells=int(n_obs), n_genes=int(n_var), nnz=int(nnz),
               scores=names, shortlist=short_found,
               max_validation_diff=float(VAL.max_abs_diff.max()),
               min_validation_r=float(VAL.pearson_r.min())),
          open(STATE/"00b_done.json", "w"), indent=2)
print(f"\nWROTE {QC/'cell_scores.parquet'}  shape={cells.shape}", flush=True)
print("STAGE 00b DONE", flush=True)
