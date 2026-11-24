# %% [markdown]
# # 07 - MuSpAn spatial proximity: does the relay look like a relay?
#
# Stages 03-05 asked *where* the hot zones are. This asks *how far apart things sit*, which is
# the question a hot-zone overlap cannot answer.
#
# **The discrimination this stage exists for.** The single-cell work says the adenosine machinery
# is a two-cell macrophage relay: SPP1-TAMs carry CD38 and CD203a, *other* TAMs carry CD73. If
# that is true in tissue, the enzymes should sit in **adjacent, non-overlapping** cells. A
# co-expression model says the same cells carry both. Those two predictions give the same sign
# under any single-number association statistic - including bivariate Moran's I - but different
# **shapes** under a distance-resolved one:
#
# | cross-PCF g(r) | reading |
# |---|---|
# | peak at r ~ 0, decaying | co-expression: the same cells carry both enzymes |
# | **dip at 0, peak at ~one cell diameter** | **two-cell relay** |
# | flat at 1 | no relationship beyond chance |
#
# **Two resolutions, deliberately.**
# * **Raw positive cells** (`gene > 0`) - cell resolution, no smoothing. This is the one that can
#   see a one-cell offset.
# * **Gi\* zones** (top 5% of z) - tissue scale. Note these are already smoothed over a k=25
#   neighbourhood (~30 um median radius), so *nothing below ~30 um is informative in the zone
#   version*. Only the raw-cell version can speak to adjacency.
#
# Bivariate Moran's I is computed too, since it is the conventional summary, but it is reported
# as a scalar companion to the curve rather than as the answer.
#
# Outputs: `proximity/cross_pcf.csv`, `proximity/bivariate_moran.csv`,
# `proximity/pcf_effects.csv`, `figures/F07_*`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json, time, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.neighbors import NearestNeighbors
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import muspan as ms

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, HOT, PRX, FIG, STATE = OUT/"qc", OUT/"hotspots", OUT/"proximity", OUT/"figures", OUT/"_state"
PRX.mkdir(parents=True, exist_ok=True)

K_PRIM, TOP_Q = 25, 0.95
MAX_R, STEP, WIDTH = 200.0, 5.0, 10.0     # 5 um steps: cells are ~7-9 um apart
MAXPTS = 6000                              # subsample cap per population, for runtime
SEED = 0

MAN = pd.read_csv(QC/"sample_manifest.csv", dtype={"tumor_loc": str, "replicate_num": str})
Z = pd.read_parquet(HOT/f"gistar_z_k{K_PRIM}.parquet")
SCO = pd.read_parquet(QC/"cell_scores.parquet")
FIELDS = [c[3:] for c in Z.columns if c.startswith("z__")]
sections = sorted(Z.tissue.unique())
rng = np.random.default_rng(SEED)
print(f"{len(Z):,} cells, {len(sections)} sections", flush=True)

for f in FIELDS:
    Z[f"t_{f}"] = Z[f"z__{f}"] >= Z.groupby("tissue")[f"z__{f}"].transform(lambda v: v.quantile(TOP_Q))

GENE = {"CD73": "g_Nt5e", "CD39": "g_Entpd1", "CD38": "g_Cd38", "CD203a": "g_Enpp1"}
ZONE = {"CD73z": "g_Nt5e__dreg", "CD39z": "g_Entpd1__dreg", "CD38z": "g_Cd38__dreg",
        "CD203az": "g_Enpp1__dreg", "cAMPz": "cAMP_response__dreg",
        "cytotoxz": "Cytotoxic_custom", "MHCIIz": "MHCII_custom", "depthz": "depth_log10umi"}
CT = ["CD8_T", "NK", "M2_like_Mac", "M1_like_Mac", "Classical_Mono", "Cancer_cell"]

# raw-cell pairs (cell resolution - these can see a one-cell offset)
#
# DEPTH CONTROL. "gene > 0" is a detection call, and a deeply sequenced cell detects *everything*.
# Since depth is itself spatially clustered, any two detection populations will co-locate for
# purely technical reasons. So for each enzyme a **detection-matched depth control** is built:
# the same number of cells, taken as the highest total-UMI cells in that section. If
# g(r) for (CD73 x CD39) looks like g(r) for (CD73 x UMIhi_CD39), the co-location is depth and
# not biology. Every raw-cell pair below has its control twin.
PAIRS_RAW = [("CD73", "CD39"), ("CD73", "CD38"), ("CD73", "CD203a"), ("CD38", "CD203a"),
             ("CD39", "CD38"), ("CD73", "CD73")]
PAIRS_CTRL = [("CD73", "UMIhi_CD39"), ("CD73", "UMIhi_CD38"), ("CD73", "UMIhi_CD203a"),
              ("CD38", "UMIhi_CD203a"), ("UMIhi_CD73", "UMIhi_CD39")]
# zone pairs (tissue scale - uninformative below ~30 um by construction)
PAIRS_ZONE = [("CD73z", "cytotoxz"), ("CD73z", "cAMPz"), ("CD73z", "MHCIIz"),
              ("CD73z", "depthz"), ("CD73z", "CD38z"), ("CD73z", "CD203az")]
# zone vs annotated cell type
PAIRS_CT = [("CD73z", c) for c in CT] + [("CD203az", c) for c in ["M2_like_Mac", "CD8_T", "NK"]]

# %% [markdown]
# ## 1. Cross-PCF per section

# %%
def sub(idx, cap=MAXPTS):
    return idx if len(idx) <= cap else rng.choice(idx, cap, replace=False)

rows, t0 = [], time.time()
for si, tis in enumerate(sections):
    m = (Z.tissue == tis).to_numpy()
    xy = Z.loc[m, ["x_um", "y_um"]].to_numpy()
    sco = SCO.loc[m]; zz = Z.loc[m]
    n = len(xy)
    POP = {}
    umi = sco.total_umi.to_numpy()
    order_umi = np.argsort(-umi)                       # deepest cells first
    for nm, g in GENE.items():
        ix = np.flatnonzero(sco[g].to_numpy() > 0)
        POP[nm] = ix
        POP["UMIhi_" + nm] = order_umi[:len(ix)]       # detection-matched depth control
    for nm, f in ZONE.items():
        if f"t_{f}" in zz: POP[nm] = np.flatnonzero(zz[f"t_{f}"].to_numpy())
    ctv = sco.c2l_consolidated.to_numpy()
    for c in CT: POP[c] = np.flatnonzero(ctv == c)

    d = ms.domain(tis); d.add_points(xy, "cells")
    for nm, ix in POP.items():
        lab = np.zeros(n, dtype=int); lab[ix] = 1
        d.add_labels(f"p_{nm}", lab, add_labels_to="cells")

    for kind, pairs in [("raw_cell", PAIRS_RAW), ("depth_control", PAIRS_CTRL),
                        ("zone", PAIRS_ZONE), ("zone_vs_celltype", PAIRS_CT)]:
        for A, B in pairs:
            if A not in POP or B not in POP: continue
            if len(POP[A]) < 60 or len(POP[B]) < 60: continue
            ia, ib = sub(POP[A]), sub(POP[B])
            la = np.zeros(n, int); la[ia] = 1; d.add_labels("qa", la, add_labels_to="cells")
            lb = np.zeros(n, int); lb[ib] = 1; d.add_labels("qb", lb, add_labels_to="cells")
            qa = ms.query.query(d, ("label", "qa"), "is", 1)
            qb = ms.query.query(d, ("label", "qb"), "is", 1)
            try:
                r, g = ms.spatial_statistics.cross_pair_correlation_function(
                    d, qa, qb, max_R=MAX_R, annulus_step=STEP, annulus_width=WIDTH)
            except Exception as e:
                print(f"    ! {tis} {A}x{B}: {type(e).__name__}", flush=True); continue
            for rr, gg in zip(np.asarray(r, float), np.asarray(g, float)):
                rows.append(dict(tissue=tis, kind=kind, A=A, B=B, r_um=float(rr), g=float(gg),
                                 n_A=len(POP[A]), n_B=len(POP[B])))
    print(f"  [{si+1:>2}/{len(sections)}] {tis:<22} {time.time()-t0:>6.0f}s", flush=True)

PCF = pd.DataFrame(rows).merge(MAN[["tissue", "condition", "tumor_loc", "car", "rt"]], on="tissue")
PCF.to_csv(PRX/"cross_pcf.csv", index=False)
print(f"\ncross-PCF done in {time.time()-t0:.0f}s | {len(PCF):,} rows", flush=True)

# %% [markdown]
# ## 2. The relay shape test
#
# For each enzyme pair, the ratio of g(r) at contact range to g(r) at zero. A relay predicts
# `g(10-25 um) > g(0-5 um)`; co-expression predicts the opposite.

# %%
def band(df, lo, hi):
    return df[(df.r_um >= lo) & (df.r_um <= hi)].groupby(["tissue", "A", "B"]).g.mean()

raw = PCF[PCF.kind.isin(["raw_cell", "depth_control"])]
shape = pd.concat([band(raw, 0, 5).rename("g_0_5"), band(raw, 10, 25).rename("g_10_25"),
                   band(raw, 40, 80).rename("g_40_80"),
                   band(raw, 150, 200).rename("g_150_200")], axis=1).reset_index()
shape["relay_ratio"] = shape.g_10_25 / shape.g_0_5
shape = shape.merge(MAN[["tissue", "condition", "tumor_loc", "car", "rt"]], on="tissue")
shape.to_csv(PRX/"relay_shape.csv", index=False)
print("\nRelay shape, median over 32 sections (g>1 = co-location above chance):")
print(shape.groupby(["A", "B"])[["g_0_5", "g_10_25", "g_40_80", "g_150_200", "relay_ratio"]]
      .median().round(3).to_string(), flush=True)
print("\n  relay_ratio > 1 => the two enzymes are in NEIGHBOURING cells more than in the SAME cell")
print("  compare each CD73 x <enzyme> row against its CD73 x UMIhi_<enzyme> depth control:")
print("  if the two match, the co-location is sequencing depth, not biology.", flush=True)

# %% [markdown]
# ## 3. Bivariate Moran's I
#
# MuSpAn's `morans_i` is univariate, so this is computed directly on the same binary kNN graph
# Gi* uses: I_xy = mean_i( z_x[i] * mean_j in N(i)( z_y[j] ) ). Reported as the conventional
# scalar summary - it cannot separate overlap from adjacency, which is what section 2 is for.

# %%
BIV = [("g_Nt5e__dreg", "g_Entpd1__dreg"), ("g_Nt5e__dreg", "g_Cd38__dreg"),
       ("g_Nt5e__dreg", "g_Enpp1__dreg"), ("g_Cd38__dreg", "g_Enpp1__dreg"),
       ("g_Nt5e__dreg", "Cytotoxic_custom"), ("g_Nt5e__dreg", "cAMP_response__dreg"),
       ("g_Nt5e__dreg", "MHCII_custom"), ("g_Nt5e__dreg", "PGE2_response__dreg"),
       ("g_Nt5e__dreg", "depth_log10umi"), ("cAMP_response__dreg", "PGE2_response__dreg")]
VAL = SCO.copy()
for f in ["g_Nt5e", "g_Entpd1", "g_Cd38", "g_Enpp1"]:
    lu = np.log10(np.maximum(VAL.total_umi.values, 1.0)); y = VAL[f].values.astype(float)
    res = np.empty_like(y)
    for t in VAL.tissue.unique():
        mm = (VAL.tissue == t).to_numpy()
        a, b = np.polyfit(lu[mm], y[mm], 1); res[mm] = y[mm] - (a*lu[mm]+b) + y[mm].mean()
    VAL[f + "__dreg"] = res
VAL["depth_log10umi"] = np.log10(np.maximum(VAL.total_umi.values, 1.0))

bm, t0 = [], time.time()
for tis in sections:
    m = (Z.tissue == tis).to_numpy()
    xy = Z.loc[m, ["x_um", "y_um"]].to_numpy()
    sw = min(K_PRIM + 1, len(xy))
    _, idx = NearestNeighbors(n_neighbors=sw).fit(xy).kneighbors(xy)
    cache = {}
    def zsc(f):
        if f not in cache:
            v = VAL.loc[m, f].to_numpy(float)
            cache[f] = (v - v.mean()) / (v.std() or 1.0)
        return cache[f]
    for a, b in BIV:
        if a not in VAL.columns or b not in VAL.columns: continue
        za, zb = zsc(a), zsc(b)
        lag_b = zb[idx].mean(axis=1)
        I = float(np.mean(za * lag_b))
        null = np.array([float(np.mean(rng.permutation(za) * lag_b)) for _ in range(199)])
        bm.append(dict(tissue=tis, a=a, b=b, I=I, z=(I - null.mean())/(null.std() or 1),
                       p=(np.sum(np.abs(null) >= abs(I)) + 1)/200))
BM = pd.DataFrame(bm).merge(MAN[["tissue", "condition", "tumor_loc", "car", "rt"]], on="tissue")
BM.to_csv(PRX/"bivariate_moran.csv", index=False)
print(f"\nBivariate Moran's I, median over sections ({time.time()-t0:.0f}s):")
print(BM.groupby(["a", "b"])[["I", "z"]].median().sort_values("I", ascending=False)
      .round(3).to_string(), flush=True)

# %% [markdown]
# ## 4. Treatment effects on proximity
#
# Section as the replicate, exact relabelling, as everywhere else.

# %%
EFFECTS = {
    "RT Tu1":   [("PSCA", ("RTCyPSCA", "CyPSCA", "1")), ("TAG72", ("RTCyT72", "CyT72", "1"))],
    "RT Tu2":   [("PSCA", ("RTCyPSCA", "CyPSCA", "2")), ("TAG72", ("RTCyT72", "CyT72", "2"))],
    "PSCA Tu1": [("no RT", ("CyPSCA", "CyT72", "1")), ("RT", ("RTCyPSCA", "RTCyT72", "1"))],
    "PSCA Tu2": [("no RT", ("CyPSCA", "CyT72", "2")), ("RT", ("RTCyPSCA", "RTCyT72", "2"))],
}
def _ab(df, col, A, B, site):
    d = df[(df.tumor_loc.astype(str) == site) & df.condition.isin([A, B])]
    a = d.loc[d.condition == A, col].dropna().to_numpy(float)
    b = d.loc[d.condition == B, col].dropna().to_numpy(float)
    return (a, b) if len(a) >= 2 and len(b) >= 2 else None
def _rnull_aff(a, b):
    y = np.r_[np.asarray(a, float), np.asarray(b, float)]
    k, n = len(a), len(a)+len(b); mm = n-k; ar = np.arange(n)
    combs = list(itertools.combinations(range(n), k))
    vals = np.empty(len(combs)); coef = np.empty(len(combs))
    for i, c in enumerate(combs):
        msk = np.isin(ar, c); vals[i] = y[msk].mean() - y[~msk].mean()
        j = sum(1 for q in c if q < k); coef[i] = -(j/k - (k-j)/mm)
    i0 = combs.index(tuple(range(k)))
    o = np.r_[i0, np.delete(np.arange(len(combs)), i0)]
    return vals[o], coef[o]
def _p(v): return float(np.mean(np.abs(v) >= abs(v[0]) - 1e-12))
def _comb_aff(ps):
    V, C = ps[0]
    for k, (vb, cb) in enumerate(ps[1:], start=2):
        V = ((V[:, None]*(k-1) + vb[None, :])/k).ravel()
        C = ((C[:, None]*(k-1) + cb[None, :])/k).ravel()
    return V, C
def _invert(V, C, alpha=0.05, grid=1201):
    if 2.0/len(V) > alpha: return np.nan, np.nan
    est = V[0]; sp = max(np.abs(V).max(), abs(est))*3 + 1e-9
    ds = np.linspace(est-sp, est+sp, grid)
    S = V[None, :] + ds[:, None]*C[None, :]
    ok = ds[(np.abs(S) >= np.abs(S[:, :1]) - 1e-12).mean(1) > alpha]
    if not len(ok): return np.nan, np.nan
    h = ds[1]-ds[0]; return float(ok.min()-h/2), float(ok.max()+h/2)
def effect_rows(df, col, **keys):
    out = []
    for eff, strata in EFFECTS.items():
        cc = {lab: _ab(df, col, *cell) for lab, cell in strata}
        affs, labs = {}, []
        for lab, ab in cc.items():
            if ab is None: continue
            labs.append(lab); affs[lab] = _rnull_aff(*ab)
            V, C = affs[lab]; lo, hi = _invert(V, C)
            out.append(dict(**keys, effect=eff, part=lab, est=float(V[0]), lo=lo, hi=hi,
                            p=_p(V), p_floor=2.0/len(V)))
        if len(labs) == 2:
            V, C = _comb_aff([affs[l] for l in labs]); lo, hi = _invert(V, C)
            out.append(dict(**keys, effect=eff, part="pooled", est=float(V[0]), lo=lo, hi=hi,
                            p=_p(V), p_floor=2.0/len(V)))
    return out

eff = []
for (A, B), d in PCF[PCF.kind.isin(["zone", "zone_vs_celltype"])].groupby(["A", "B"]):
    for lo, hi, nm in [(0, 25, "g_near"), (40, 100, "g_mid")]:
        w = (d[(d.r_um >= lo) & (d.r_um <= hi)].groupby("tissue").g.mean().reset_index()
             .merge(MAN[["tissue", "condition", "tumor_loc"]], on="tissue"))
        if len(w) < 8: continue
        eff += effect_rows(w, "g", pair=f"{A} x {B}", metric=nm)
for (a, b), d in BM.groupby(["a", "b"]):
    eff += effect_rows(d, "I", pair=f"{a} x {b}", metric="bivariate_moran_I")
for (A, B), d in shape.groupby(["A", "B"]):
    eff += effect_rows(d, "relay_ratio", pair=f"{A} x {B}", metric="relay_ratio")
EFF = pd.DataFrame(eff); EFF.to_csv(PRX/"pcf_effects.csv", index=False)
sig = EFF[(EFF.part == "pooled") & (EFF.p < 0.05)]
print(f"\n{len(EFF)} effect rows | {len(sig)} pooled effects at p<0.05:")
if len(sig): print(sig.sort_values("p")[["pair", "metric", "effect", "est", "lo", "hi", "p"]]
                   .head(25).round(4).to_string(index=False), flush=True)

# %% [markdown]
# ## 5. Figures

# %%
ARM_COL = {"NoTx": "#8d8d8d", "CyPSCA": "#1f77b4", "CyT72": "#17becf",
           "RTCyPSCA": "#d62728", "RTCyT72": "#ff7f0e"}
ARM_LAB = {"NoTx": "NoTx", "CyPSCA": "PSCA", "CyT72": "TAG72",
           "RTCyPSCA": "RT+PSCA", "RTCyT72": "RT+TAG72"}
def pcf_panel(ax, d, title, show_leg=False):
    for cond, s in d.groupby("condition"):
        m = s.groupby("r_um").g.mean(); se = s.groupby("r_um").g.sem()
        ax.plot(m.index, m.values, lw=1.6, color=ARM_COL.get(cond, "k"),
                label=ARM_LAB.get(cond, cond))
        ax.fill_between(m.index, m-se, m+se, color=ARM_COL.get(cond, "k"), alpha=0.13, lw=0)
    ax.axhline(1, color="#555", ls="--", lw=0.8)
    ax.set_title(title, fontsize=9.5); ax.grid(alpha=0.18, lw=0.5); ax.tick_params(labelsize=8)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    if show_leg: ax.legend(frameon=False, fontsize=7.5)

for kind, pairs, fname, supt, sub_ in [
    ("depth_control", PAIRS_CTRL, "F07_depth_control_pcf",
     "Depth control: the same analysis on detection-matched high-UMI cells",
     "if these look like the panel above, the enzyme co-location is sequencing depth"),
    ("raw_cell", PAIRS_RAW, "F07_relay_cross_pcf",
     "Adenosine enzymes: are they in the same cells or neighboring cells?",
     "cross-PCF on raw positive cells (gene > 0), no smoothing. g(r)=1 is chance. "
     "A dip at r=0 with a peak near one cell diameter is the two-cell relay signature."),
    ("zone", PAIRS_ZONE, "F07_zone_cross_pcf",
     "Gi* zone proximity",
     "cross-PCF between top-5% Gi* zones. Zones are smoothed over a ~30 um neighborhood, "
     "so nothing below ~30 um is informative here."),
    ("zone_vs_celltype", PAIRS_CT, "F07_zone_celltype_pcf",
     "Adenosine zones and annotated cell types",
     "cross-PCF between a Gi* zone and a c2l cell-type population. g<1 at short r = exclusion.")]:
    d0 = PCF[PCF.kind == kind]
    pr = [p for p in pairs if ((d0.A == p[0]) & (d0.B == p[1])).any()]
    if not pr: continue
    nc = min(3, len(pr)); nr = int(np.ceil(len(pr)/nc))
    fig, axs = plt.subplots(nr, nc, figsize=(5.4*nc, 3.5*nr), squeeze=False)
    for ax, (A, B) in zip(axs.ravel(), pr):
        pcf_panel(ax, d0[(d0.A == A) & (d0.B == B)], f"{A}  x  {B}", ax is axs.ravel()[0])
    for ax in axs.ravel()[len(pr):]: ax.axis("off")
    fig.supxlabel("r (um)", fontsize=10); fig.supylabel("cross-PCF  g(r)", fontsize=10)
    fig.suptitle(supt, fontsize=14, color="#c0392b", weight="bold", y=1.0)
    fig.text(0.5, 0.962, sub_, ha="center", fontsize=8.6, color="#666", wrap=True)
    fig.tight_layout(rect=[0.015, 0.015, 1, 0.945])
    fig.savefig(FIG/f"{fname}.png", dpi=170, bbox_inches="tight")
    fig.savefig(FIG/f"{fname}.pdf", bbox_inches="tight"); plt.close(fig)
    print(f"wrote {fname}", flush=True)

json.dump(dict(stage="07", status="done", n_pcf_rows=int(len(PCF)), n_effects=int(len(EFF)),
               max_R=MAX_R, step=STEP, width=WIDTH, k=K_PRIM),
          open(STATE/"07_done.json", "w"), indent=2)
print("\nSTAGE 07 DONE", flush=True)
