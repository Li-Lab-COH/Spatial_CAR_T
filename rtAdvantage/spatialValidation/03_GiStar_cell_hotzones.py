# %% [markdown]
# # 03 - Getis-Ord Gi* hot zones on segmented cells
#
# **Replaces the tile-based stage 03** (kept in `_superseded/`). That version aggregated cells
# into 25/50/100 um squares and ran Gi* on tile fields. Three things were wrong with it:
#
# 1. **Redundant.** Gi*'s kNN *is* the pooling. Tiling then taking 8 tile-neighbours pooled twice,
#    on a grid that respects neither tissue boundary nor cell identity.
# 2. **It did not fix what it claimed to.** Tile counts scale with the number of cells in the
#    tile, so depth and density ride straight through. The confound was pooled, not removed.
# 3. **A real bug.** Macrophage tile fields used `.fillna(0)`, so "no macrophage in this tile"
#    was encoded as "macrophages here express zero" - at 25 um, 73.9% of tiles. Those fields
#    measured macrophage *presence*, not state.
#
# Here Gi* runs on the segmented cells themselves. No labels are used to build any field: zones
# are defined by expression alone, and cell-type identity enters only afterwards, as the readout.
# That is deliberate - c2l annotation is imperfect and unvalidated at protein level, so it should
# not define the thing being measured.
#
# **Gi\*** is the project's own implementation (`Spatial_Org_Analysis/gistar_utils.py`), not
# PySAL: binary kNN weights with self included, z-scored against the section's own mean and
# variance. The kNN graph is built once per (section, k) and reused by every field.
#
# **The null.** Under random relabelling with fixed k the null distribution of the local sum is
# the *same for every cell* - it is the sum of k+1 values drawn from that section's own values -
# so it only has to be characterised once per (section, field, k). Two ways to use it:
#
# * The **analytic** route standardises by its first two moments and reads the tail off a normal.
#   That is the classic Gi* z. It is inflated when the field is sparse and skewed: at k=25 it
#   calls 1.80% of cells hot for `Entpd1` where the true null gives 0.09%, a 20x overstatement.
# * **Monte Carlo** has a resolution floor. 200,000 draws cannot return p below 5e-6, while BH
#   over ~65,000 cells needs p < 8e-7 for even the top cell - so it reports 0.00% hot for
#   `Cd38`, `Enpp1`, `Adora2a` and `Adora2b`, which is a property of the simulation, not of the
#   tissue.
#
# So the tail is computed by **saddlepoint approximation** (Lugannani-Rice) on the exact
# empirical cumulant generating function of the section's values. It is accurate far into the
# tail, has no resolution floor, and needs no normality assumption - which is what the adenosine
# genes require, `Enpp1` being detected in 0.8% of cells. Section 3b checks it against Monte
# Carlo in the range where Monte Carlo is still valid.
#
# **Depth bake-off.** Every field is run twice: as scored, and with log10(total UMI) regressed
# out within section. `depth_log10umi` is itself run as a field, so each result can be checked
# against the map of sequencing depth directly.
#
# Outputs: `hotspots/gistar_z_k{K}.parquet`, `hotspots/hotzone_summary.csv`,
# `hotspots/null_comparison.csv`, `figures/F03_*`, `_state/03_done.json`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, HOT, FIG, STATE = OUT/"qc", OUT/"hotspots", OUT/"figures", OUT/"_state"
for d in (HOT, FIG, STATE): d.mkdir(parents=True, exist_ok=True)

KS       = [10, 25, 50]
K_PRIM   = 25
ALPHA    = 0.05
NSIM     = 200_000      # draws for the empirical permutation null
SEED     = 0

cells = pd.read_parquet(QC/"cell_scores.parquet")
print(f"{len(cells):,} cells x {cells.shape[1]} columns", flush=True)

# ---------------------------------------------------------------------------
# Fields. Adenosine enzymes and receptors are single genes (log CP10k, no control subtraction).
# Programs are score_genes scores. Every field also gets a depth-regressed twin.
# ---------------------------------------------------------------------------
GENE_FIELDS = ["g_Nt5e", "g_Entpd1", "g_Cd38", "g_Enpp1", "g_Adora2a", "g_Adora2b"]
SCORE_FIELDS = ["MHCII_custom", "MHCII_msigdb", "Cytotoxic_custom", "Cytotoxic_msigdb",
                "IFNg_custom", "IFNg_msigdb", "cAMP_response", "GalphaS", "PGE2_response",
                "SPP1_TREM2_custom"]
GENE_FIELDS  = [f for f in GENE_FIELDS if f in cells.columns]
SCORE_FIELDS = [f for f in SCORE_FIELDS if f in cells.columns]

# depth control field
cells["depth_log10umi"] = np.log10(np.maximum(cells.total_umi.values, 1.0))

# %% [markdown]
# ## 1. Depth-regressed twins for the single-gene fields
#
# Stage 00b built `__dreg` twins for the pathway scores only. Single genes get CP10k but no
# control-gene subtraction, so if the depth regression matters anywhere it should matter most
# here. Built the same way: residual on log10 UMI within section, section mean added back.

# %%
tis_all = cells["tissue"].astype(str).values
lu = cells["depth_log10umi"].values
for f in GENE_FIELDS:
    y = cells[f].values.astype(float); res = np.empty_like(y)
    for t in np.unique(tis_all):
        m = tis_all == t
        a, b = np.polyfit(lu[m], y[m], 1)
        res[m] = y[m] - (a*lu[m] + b) + y[m].mean()
    cells[f + "__dreg"] = res.astype(np.float32)

FIELDS = ([f for f in GENE_FIELDS] + [f + "__dreg" for f in GENE_FIELDS]
          + [f for f in SCORE_FIELDS] + [f + "__dreg" for f in SCORE_FIELDS]
          + ["depth_log10umi"])
FIELDS = [f for f in FIELDS if f in cells.columns]
KIND = {f: ("gene" if f.replace("__dreg", "") in GENE_FIELDS else
            "depth" if f == "depth_log10umi" else "score") for f in FIELDS}
DREG = {f: f.endswith("__dreg") for f in FIELDS}
print(f"{len(FIELDS)} fields:\n  " + "\n  ".join(FIELDS), flush=True)

DET = {}
for f in FIELDS:
    base = f.replace("__dreg", "")
    DET[f] = float((cells[base].values > 0).mean()) if KIND[f] == "gene" else np.nan

# %% [markdown]
# ## 2. Gi\*
#
# Ported from `Spatial_Org_Analysis/gistar_utils.py::calc_getis_ord_gi_star`. Binary weights,
# self included (Gi*, not Gi); sum_w = sum_w2 = k+1.

# %%
def gistar_z(values, idx):
    """idx: (n, k+1) neighbour indices including self. Returns z and the local sums."""
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    local = v[idx].sum(axis=1)
    xbar = v.mean(); s = v.std(ddof=0)
    sw = idx.shape[1]
    if s <= 0: return np.zeros(n), local
    denom = s * np.sqrt((n * sw - sw**2) / (n - 1))
    return (local - xbar * sw) / denom, local


def _bin_values(v, nbin=1200):
    """Collapse the section's values to at most nbin weighted support points. The CGF only needs
    the empirical distribution, and this makes every saddlepoint evaluation O(nbin) not O(n)."""
    u = np.unique(v)
    if u.size <= nbin:
        vb, cnt = np.unique(v, return_counts=True)
        return vb, cnt / cnt.sum()
    qs = np.unique(np.quantile(v, np.linspace(0, 1, nbin + 1)))
    idx = np.clip(np.searchsorted(qs, v, side="right") - 1, 0, qs.size - 2)
    cnt = np.bincount(idx, minlength=qs.size - 1).astype(float)
    tot = np.bincount(idx, weights=v, minlength=qs.size - 1)
    keep = cnt > 0
    return tot[keep] / cnt[keep], cnt[keep] / cnt.sum()


def _cgf(t, vb, w, m):
    """K, K', K'' at each t for the sum of m iid draws from (vb, w). Log-sum-exp stabilised."""
    z = t[:, None] * vb[None, :]
    mx = z.max(axis=1, keepdims=True)
    e = np.exp(z - mx)
    M0 = (w * e).sum(1); M1 = (w * vb * e).sum(1); M2 = (w * vb**2 * e).sum(1)
    mu = M1 / M0
    return m * (np.log(M0) + mx[:, 0]), m * mu, m * np.maximum(M2 / M0 - mu**2, 1e-300)


def saddlepoint_tails(local, v, sw, ngrid=600):
    """Lugannani-Rice right/left tail probabilities for the local sum, via the exact empirical
    CGF of this section's values. Evaluated on a monotone grid of saddlepoints and interpolated
    at the observed sums, so the cost does not scale with the number of cells."""
    vb, w = _bin_values(np.asarray(v, float))
    sd = float(np.std(v)) or 1.0
    # widen the grid until K'(t) brackets every observed local sum
    A = 4.0 / sd
    for _ in range(40):
        t = np.unique(np.r_[-np.geomspace(1e-6, A, ngrid // 2)[::-1], 0.0,
                            np.geomspace(1e-6, A, ngrid // 2)])
        K, Kp, Kpp = _cgf(t, vb, w, sw)
        if Kp[0] <= local.min() and Kp[-1] >= local.max(): break
        A *= 2.0
    with np.errstate(all="ignore"):
        arg = 2.0 * (t * Kp - K)
        wgt = np.sign(t) * np.sqrt(np.maximum(arg, 0.0))
        u = t * np.sqrt(Kpp)
        tail = norm.sf(wgt) - norm.pdf(wgt) * (1.0 / np.where(np.abs(wgt) < 1e-8, np.nan, wgt)
                                               - 1.0 / np.where(np.abs(u) < 1e-300, np.nan, u))
    # t -> 0 is the removable singularity; fall back to the normal there
    bad = ~np.isfinite(tail) | (tail <= 0) | (tail >= 1)
    if bad.any():
        zc = (Kp - Kp[np.argmin(np.abs(t))]) / np.sqrt(Kpp)
        tail[bad] = norm.sf(zc[bad])
    tail = np.clip(tail, 1e-300, 1.0)
    order = np.argsort(Kp)
    p_hot = np.interp(local, Kp[order], np.log(tail[order]))
    p_hot = np.exp(np.clip(p_hot, -700, 0))
    return p_hot, np.clip(1.0 - p_hot, 1e-300, 1.0)


def mc_tails(local, v, sw, rng, nsim=NSIM):
    """Monte Carlo reference, used only to check the saddlepoint where MC is still valid."""
    draws = np.sort(v[rng.integers(0, v.size, size=(nsim, sw))].sum(axis=1))
    return (nsim - np.searchsorted(draws, local, side="left") + 1) / (nsim + 1)


def bh(p):
    return multipletests(np.clip(p, 1e-12, 1.0), method="fdr_bh")[1]

# %% [markdown]
# ## 3. Run: one kNN graph per (section, k), every field reused on it

# %%
summary, nullcmp = [], []
Z = {k: np.full((len(cells), len(FIELDS)), np.nan, dtype=np.float32) for k in KS}
HOTF = {k: np.zeros((len(cells), len(FIELDS)), dtype=bool) for k in KS}
COLDF = {k: np.zeros((len(cells), len(FIELDS)), dtype=bool) for k in KS}

sections = sorted(cells["tissue"].astype(str).unique())
t_start = time.time()
for si, tis in enumerate(sections):
    m = np.flatnonzero(tis_all == tis)
    xy = cells.loc[cells.index[m], ["x_um", "y_um"]].to_numpy()
    n = len(m)
    for k in KS:
        sw = min(k + 1, n)
        nn = NearestNeighbors(n_neighbors=sw).fit(xy)
        dist, idx = nn.kneighbors(xy)
        med_r = float(np.median(dist[:, -1]))        # physical radius this k corresponds to
        for fi, f in enumerate(FIELDS):
            v = cells[f].values[m].astype(np.float64)
            z, local = gistar_z(v, idx)
            q_hot_a = bh(norm.sf(z)); q_cold_a = bh(norm.cdf(z))
            p_hot_e, p_cold_e = saddlepoint_tails(local, v, sw)
            q_hot_e = bh(p_hot_e); q_cold_e = bh(p_cold_e)
            hot = q_hot_e < ALPHA; cold = q_cold_e < ALPHA
            Z[k][m, fi] = z.astype(np.float32)
            HOTF[k][m, fi] = hot; COLDF[k][m, fi] = cold
            summary.append(dict(tissue=tis, k=k, field=f, kind=KIND[f], dreg=DREG[f],
                                n_cells=n, median_knn_radius_um=med_r, detect_frac=DET[f],
                                mean_z=float(z.mean()), sd_z=float(z.std()),
                                ))
            # NOTE 2026-11-24: frac_hot / frac_cold / frac_hot_analytic / frac_cold_analytic
            # are no longer emitted. Gi* is a measurement of local elevation, not a test of a
            # biological hypothesis, so a per-cell significance call corrected across ~65,000
            # autocorrelated cells is the wrong frame. The zone has always been the top (or
            # bottom) 5% of z within section, recomputed downstream from z__<field>; these
            # flags marked 8-25% of cells and were only ever a trap. The saddlepoint tails are
            # still computed because `nullcmp` documents the normal approximation's failure.
            nullcmp.append(dict(tissue=tis, k=k, field=f,
                                analytic_hot=float((q_hot_a < ALPHA).mean()),
                                empirical_hot=float(hot.mean()),
                                ratio=float((q_hot_a < ALPHA).sum() + 1) / (hot.sum() + 1)))
    el = time.time() - t_start
    print(f"  [{si+1:>2}/{len(sections)}] {tis:<22} n={n:>7,}  {el:>6.0f}s "
          f"(eta {el/(si+1)*(len(sections)-si-1):.0f}s)", flush=True)

# ---- 3b. saddlepoint vs Monte Carlo, in the range where Monte Carlo is still valid ----
# MC cannot resolve below 1/(NSIM+1). The two are compared only over p > 1e-4, where MC has at
# least ~20 hits and is a fair reference.
chk = []
rng2 = np.random.default_rng(7)
for tis in sections[:4]:
    m = np.flatnonzero(tis_all == tis)
    xy = cells.loc[cells.index[m], ["x_um", "y_um"]].to_numpy()
    sw = min(K_PRIM + 1, len(m))
    _, idx = NearestNeighbors(n_neighbors=sw).fit(xy).kneighbors(xy)
    for f in ["g_Nt5e", "g_Entpd1", "g_Enpp1", "MHCII_custom", "Cytotoxic_custom"]:
        if f not in FIELDS: continue
        v = cells[f].values[m].astype(np.float64)
        _, local = gistar_z(v, idx)
        ps, _ = saddlepoint_tails(local, v, sw)
        pm = mc_tails(local, v, sw, rng2)
        ok = pm > 1e-4
        if ok.sum() < 100: continue
        chk.append(dict(tissue=tis, field=f, n=int(ok.sum()),
                        log10_rmse=float(np.sqrt(np.mean((np.log10(ps[ok]) - np.log10(pm[ok]))**2))),
                        median_ratio=float(np.median(ps[ok] / pm[ok]))))
CHK = pd.DataFrame(chk)
CHK.to_csv(HOT/"saddlepoint_vs_mc.csv", index=False)
print("\nSaddlepoint vs Monte Carlo (p > 1e-4 only, where MC is valid):", flush=True)
print(CHK.groupby("field")[["log10_rmse", "median_ratio"]].median().round(4).to_string(), flush=True)

SUM = pd.DataFrame(summary)
SUM.to_csv(HOT/"hotzone_summary.csv", index=False)
pd.DataFrame(nullcmp).to_csv(HOT/"null_comparison.csv", index=False)
print(f"\nGi* done in {time.time()-t_start:.0f}s", flush=True)

# %% [markdown]
# ## 4. Save per-cell z and hot/cold flags

# %%
for k in KS:
    df = pd.DataFrame(Z[k], columns=[f"z__{f}" for f in FIELDS])
    # hot__/cold__ significance flags are deliberately NOT written - see the note in section 4
    # and 12b_strip_fdr_columns.py. Zones are the 5% quantile of z__<field>, per section.
    for c in ("tissue", "condition", "tumor_loc", "c2l_consolidated", "x_um", "y_um"):
        if c in cells.columns: df[c] = cells[c].values
    df.to_parquet(HOT/f"gistar_z_k{k}.parquet", index=False)
    print(f"  wrote gistar_z_k{k}.parquet  {df.shape}", flush=True)

# %% [markdown]
# ## 5. Null comparison - does the normal approximation hold?

# %%
NC = pd.DataFrame(nullcmp)
piv = (NC[NC.k == K_PRIM].groupby("field")[["analytic_hot", "empirical_hot"]].median() * 100)
piv["x_inflation"] = piv.analytic_hot / piv.empirical_hot.replace(0, np.nan)
piv["detect_%"] = [100*DET[f] if np.isfinite(DET[f]) else np.nan for f in piv.index]
print(f"\n% of cells called hot at k={K_PRIM}, median over sections:", flush=True)
print(piv.sort_values("x_inflation", ascending=False).round(2).to_string(), flush=True)

# %% [markdown]
# ## 6. Depth bake-off - does the regression move the hot zones?

# %%
bake = []
for k in KS:
    for f in [x for x in FIELDS if not DREG[x] and x != "depth_log10umi"]:
        fd = f + "__dreg"
        if fd not in FIELDS: continue
        ir, idg = FIELDS.index(f), FIELDS.index(fd), 
        idep = FIELDS.index("depth_log10umi")
        for tis in sections:
            m = tis_all == tis
            a, b, dep = HOTF[k][m, ir], HOTF[k][m, idg], HOTF[k][m, idep]
            inter = (a & b).sum(); union = (a | b).sum()
            bake.append(dict(tissue=tis, k=k, field=f,
                             frac_hot_raw=a.mean(), frac_hot_dreg=b.mean(),
                             jaccard_raw_vs_dreg=inter/union if union else np.nan,
                             jacc_raw_vs_depth=(a & dep).sum()/max((a | dep).sum(), 1),
                             jacc_dreg_vs_depth=(b & dep).sum()/max((b | dep).sum(), 1)))
BAKE = pd.DataFrame(bake)
BAKE.to_csv(HOT/"depth_bakeoff.csv", index=False)
print(f"\nDepth bake-off at k={K_PRIM} (median over sections):", flush=True)
print(BAKE[BAKE.k == K_PRIM].groupby("field")[
    ["frac_hot_raw", "frac_hot_dreg", "jaccard_raw_vs_dreg",
     "jacc_raw_vs_depth", "jacc_dreg_vs_depth"]].median().round(3).to_string(), flush=True)

json.dump(dict(stage="03", status="done", fields=FIELDS, ks=KS, k_primary=K_PRIM,
               n_sections=len(sections), alpha=ALPHA, nsim=NSIM,
               note="cell-level Gi*, tile stage superseded"),
          open(STATE/"03_done.json", "w"), indent=2)
print("\nSTAGE 03 DONE", flush=True)
