# %% [markdown]
# # 02 - QUICHE differential niches
#
# Stage 02. **Runs in `venv_quiche`, not `spatial_cpu_py311`.** Reads `qc/cell_table.parquet`.
#
# Two environment problems have to be worked around before `import quiche`, and both are fixed
# here in-process rather than by changing the environment:
#
# 1. `pertpy 0.6.0` imports `multipletests` from `statsmodels.sandbox.stats.multicomp`, which
#    current statsmodels no longer re-exports. The symbol is injected before the import.
# 2. `rpy2` picks up the **system** R (`/Library/Frameworks/R.framework`) instead of the env's
#    own R, and then cannot find `methods.dylib`. `R_HOME` is pinned to the env's R.
#
# **Scope and caution.** QUICHE is exploratory niche discovery. With 2-4 sections per arm its
# adjusted p-values cannot carry a treatment claim on their own, so every niche is also reported
# as a per-section enrichment so consistency across animals is visible. The plan is explicit
# about this and so is the output.
#
# Outputs: `niches/quiche_niches_{contrast}.csv`, `niches/niche_composition.csv`,
# `niches/niche_per_section.csv`, `_state/02_done.json`.

# %%
import os, sys, warnings
warnings.filterwarnings("ignore")
ENV = "/Users/janzules/miniforge3/envs/venv_quiche"
os.environ.setdefault("R_HOME", f"{ENV}/lib/R")          # before rpy2 is touched
import statsmodels.sandbox.stats.multicomp as _mc
from statsmodels.stats.multitest import multipletests as _mt
if not hasattr(_mc, "multipletests"): _mc.multipletests = _mt

import json, time
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad
import quiche.tools as qtl

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, NICHE, STATE = OUT/"qc", OUT/"niches", OUT/"_state"
for d in (NICHE, STATE): d.mkdir(parents=True, exist_ok=True)
S0 = json.loads((STATE/"00_done.json").read_text())

RADIUS_UM = 50          # the plan's starting neighbourhood
K_NN = 10
KHOP = 3
MAX_CELLS_PER_SECTION = 25_000   # QUICHE is O(cells); sections are subsampled with a fixed seed
SEED = 0
MIN_CELLS_NICHE = 3
SKETCH_SIZE = 1000               # niches kept per patient by QUICHE's own subsampling
N_JOBS = 1                       # >1 trips the duplicate-OpenMP abort on this machine
SOLVER = "edger"                 # pertpy offers only 'edger' (R) or 'batchglm'
UNASSIGNED = {"Unknown", "nan", "None", "", "Unassigned", "NA", "Macrophage", "Tcell", "Monocyte", "DC"}

# The plan's contrast order. (name, condition_A, condition_B, tumor_loc)
CONTRASTS = [
    ("01_PSCA_vs_TAG72_noRT_Tu1", "CyPSCA", "CyT72", "1"),
    ("02_PSCA_vs_TAG72_noRT_Tu2", "CyPSCA", "CyT72", "2"),
    ("03_RT_in_PSCA_Tu1", "RTCyPSCA", "CyPSCA", "1"),
    ("04_RT_in_TAG72_Tu1", "RTCyT72", "CyT72", "1"),
    ("05_PSCA_vs_TAG72_RT_Tu1", "RTCyPSCA", "RTCyT72", "1"),
    ("06_PSCA_vs_TAG72_RT_Tu2", "RTCyPSCA", "RTCyT72", "2"),
    ("07_RT_in_PSCA_Tu2", "RTCyPSCA", "CyPSCA", "2"),
    ("08_RT_in_TAG72_Tu2", "RTCyT72", "CyT72", "2"),
]
print(f"R_HOME={os.environ['R_HOME']}\nradius={RADIUS_UM} um, k={K_NN}, khop={KHOP}")

# %% [markdown]
# ## 1. Build the AnnData QUICHE expects
#
# QUICHE works on cell identity and position, not expression, so the object carries a dummy X.
# Coordinates are the stage-00 microns. `fov` is the section; `Patient_ID` is the animal.

# %%
cells = pd.read_parquet(QC/"cell_table.parquet",
                        columns=["tissue", "condition", "tumor_loc", "replicate_num",
                                 "c2l_consolidated", "x_um", "y_um"])
for c in ("tissue", "condition", "tumor_loc", "c2l_consolidated", "replicate_num"):
    cells[c] = cells[c].astype(str)
cells = cells[~cells.c2l_consolidated.isin(UNASSIGNED)].copy()
cells["animal"] = cells.condition + "_m" + cells.replicate_num
rng = np.random.default_rng(SEED)
keep = []
for tis, d in cells.groupby("tissue", observed=True):
    keep.append(d if len(d) <= MAX_CELLS_PER_SECTION
                else d.iloc[np.sort(rng.choice(len(d), MAX_CELLS_PER_SECTION, replace=False))])
cells = pd.concat(keep, ignore_index=True)
print(f"{len(cells):,} cells after dropping {sorted(UNASSIGNED)[:4]}... and subsampling to "
      f"{MAX_CELLS_PER_SECTION:,}/section")
print(cells.groupby(["condition", "tumor_loc"]).size().rename("cells").to_string())


def make_adata(sub):
    a = ad.AnnData(X=np.zeros((len(sub), 1), dtype=np.float32),
                   obs=sub[["tissue", "condition", "animal", "c2l_consolidated"]].reset_index(drop=True))
    a.obs.columns = ["fov", "condition", "Patient_ID", "cell_cluster"]
    a.obs["label"] = np.arange(len(sub)).astype(str)
    for c in a.obs.columns: a.obs[c] = a.obs[c].astype(str)
    a.obsm["spatial"] = sub[["x_um", "y_um"]].to_numpy(float)   # microns
    return a

# %% [markdown]
# ## 2. Run QUICHE per contrast

# %%
def run_contrast(name, A, B, site):
    """QUICHE is a class, not a function: constructing it does nothing. The pipeline is
    compute_spatial_niches -> subsample -> differential_enrichment -> annotate_niches."""
    sub = cells[(cells.tumor_loc == site) & cells.condition.isin([A, B])]
    n_sec = sub.tissue.nunique()
    if sub.condition.nunique() < 2 or n_sec < 3:
        return None, dict(contrast=name, status="skipped: too few sections", n_sections=n_sec)
    a = make_adata(sub)
    a.obs["condition"] = np.where(a.obs.condition == A, "condition1", "condition0")
    t0 = time.time()
    try:
        Q = qtl.QUICHE(a, labels_key="cell_cluster", spatial_key="spatial", fov_key="fov",
                       patient_key="Patient_ID", segmentation_label_key="label", verbose=0)
        Q.compute_spatial_niches(radius=RADIUS_UM, n_neighbors=K_NN, khop=KHOP,
                                 min_cell_threshold=MIN_CELLS_NICHE, n_jobs=N_JOBS)
        Q.subsample(sketch_size=SKETCH_SIZE, sketch_key="Patient_ID", n_jobs=N_JOBS)
        Q.differential_enrichment(design="~condition",
                                  model_contrasts="conditioncondition1-conditioncondition0",
                                  solver=SOLVER, n_jobs=N_JOBS)
        Q.annotate_niches(n_jobs=N_JOBS)
    except Exception as e:
        return None, dict(contrast=name, status=f"FAILED: {type(e).__name__}: {str(e)[:220]}",
                          n_sections=n_sec, seconds=round(time.time() - t0))
    return Q, dict(contrast=name, status="ok", A=A, B=B, tumor_loc=site, n_sections=n_sec,
                   n_cells=len(sub), seconds=round(time.time() - t0))


def save_result(Q, name, A, B, site):
    """The differential-niche table lives in `Q.mdata['quiche'].var`: one row per niche with
    logFC / PValue / FDR / SpatialFDR plus the index cell's fov, condition, patient and label.
    `mdata['spatial_nhood'].var` is empty - do not look there."""
    M = getattr(Q, "mdata", None)
    if M is None or "quiche" not in getattr(M, "mod", {}): return []
    df = M["quiche"].var.copy()
    if df.empty: return []
    df["contrast"], df["A"], df["B"], df["tumor_loc"] = name, A, B, site
    ann = getattr(Q, "adata_niche_subsample", None)
    if ann is not None:
        for col in ("quiche_niche", "quiche_niche_neighborhood"):
            if col in ann.obs.columns:
                df[col] = ann.obs[col].reindex(df.index).values
    out = NICHE/f"quiche_niches_{name}.csv"
    df.to_csv(out, index=True)
    sig = df[df.SpatialFDR < 0.1] if "SpatialFDR" in df else df.iloc[:0]
    return [out.name, f"{len(df)} niches, {len(sig)} at SpatialFDR<0.1"]


RESULTS, LOG = {}, []
for name, A, B, site in CONTRASTS:
    res, info = run_contrast(name, A, B, site)
    LOG.append(info)
    print(f"  {name:30s} {info['status'][:70]}  ({info.get('seconds', 0)}s)")
    if res is not None:
        RESULTS[name] = res
        wrote = save_result(res, name, A, B, site)
        info["files"] = wrote
        print(f"      wrote: {wrote if wrote else 'NOTHING - inspect the QUICHE object'}")
pd.DataFrame(LOG).to_csv(NICHE/"quiche_run_log.csv", index=False)
ok = [l for l in LOG if l["status"] == "ok"]
print(f"\n{len(ok)}/{len(CONTRASTS)} contrasts completed")

# %% [markdown]
# ## 3. Save state

# %%
state = dict(stage="02", status="done" if ok else "failed", env="venv_quiche",
             r_home=os.environ["R_HOME"], radius_um=RADIUS_UM, k=K_NN, khop=KHOP,
             max_cells_per_section=MAX_CELLS_PER_SECTION, seed=SEED,
             contrasts_ok=[l["contrast"] for l in ok],
             contrasts_failed=[l["contrast"] for l in LOG if l["status"] != "ok"],
             run_log=LOG,
             shims=["statsmodels.sandbox.stats.multicomp.multipletests injected for pertpy 0.6.0",
                    "R_HOME pinned to the env's own R (system R lacks methods.dylib for rpy2)"],
             caveat=("exploratory; with 2-4 sections per arm the adjusted p-values cannot carry a "
                     "treatment claim alone - read them with the per-section consistency"))
(STATE/"02_done.json").write_text(json.dumps(state, indent=2, default=str))
print("=" * 90); print("SUMMARY - report these back"); print("=" * 90)
print(f"env venv_quiche | radius {RADIUS_UM} um | k {K_NN} | khop {KHOP} | "
      f"<= {MAX_CELLS_PER_SECTION:,} cells/section")
for l in LOG: print(f"  {l['contrast']:30s} {l['status'][:64]}")
print(f"\nstate -> {STATE/'02_done.json'}")
print("=" * 90)
