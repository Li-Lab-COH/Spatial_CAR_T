# %% [markdown]
# # 04 - What is inside the hot zones, and how far does it reach
#
# Stage 03 defined hot zones from expression alone, with no cell-type label involved. This stage
# asks what is in them and around them. Because the zones were built without labels, the
# annotation can be used freely here as a readout - there is nothing circular about it.
#
# Four questions:
#
# 1. **Overlap.** Which hot zones sit on top of each other (Jaccard, odds ratio per section).
# 2. **Gradient.** Distance from every cell to the nearest adenosine-hot cell, against
#    cytotoxicity, MHC-II, cAMP response. A binary in/out contrast throws this structure away
#    and depends on where the threshold falls; the curve does not.
# 3. **Composition.** Which cell types are enriched inside each zone.
# 4. **Treatment.** Whether zone extent and zone composition move with CAR or RT, with the
#    section as the replicate and the exact-relabelling test used everywhere else in the project.
#
# Outputs: `hotspots/zone_overlap.csv`, `hotspots/distance_gradient.csv`,
# `hotspots/zone_composition.csv`, `hotspots/zone_effects.csv`, `figures/F04_*`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json, time, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, HOT, FIG, STATE = OUT/"qc", OUT/"hotspots", OUT/"figures", OUT/"_state"
FIG.mkdir(parents=True, exist_ok=True)

K_PRIM = 25
KS = [10, 25, 50]
BINS = np.array([0, 10, 25, 50, 100, 200, 400, 1e9])
BINLAB = ["in zone", "10-25", "25-50", "50-100", "100-200", "200-400", ">400"]

MAN = pd.read_csv(QC/"sample_manifest.csv", dtype={"tumor_loc": str, "replicate_num": str})
Zk = {k: pd.read_parquet(HOT/f"gistar_z_k{k}.parquet") for k in KS}
Z = Zk[K_PRIM]
SCO = pd.read_parquet(QC/"cell_scores.parquet")
FIELDS = [c[3:] for c in Z.columns if c.startswith("z__")]
print(f"{len(Z):,} cells | {len(FIELDS)} fields | k={KS}", flush=True)

ADENO_G = [f for f in ["g_Nt5e", "g_Entpd1", "g_Cd38", "g_Enpp1"] if f in FIELDS]
# Readouts are carried in BOTH forms. This matters: the adenosine field is positively correlated
# with sequencing depth (r 0.69 for Nt5e) and the lymphoid panels are negatively correlated
# (r -0.51 for Cytotoxic_custom), so a gradient between them can be produced by depth alone - and
# the sign of the cytotoxic gradient does in fact flip depending on which pair is used. Cell-type
# fractions (pct_*) cannot be confounded this way, since a cell either carries a label or not,
# which makes them the arbiter.
_RO = ["Cytotoxic_custom", "Cytotoxic_msigdb", "MHCII_custom", "MHCII_msigdb",
       "cAMP_response", "GalphaS", "PGE2_response", "IFNg_custom"]
READOUTS = [f for f in _RO if f in SCO.columns] + [f + "__dreg" for f in _RO
                                                   if f + "__dreg" in SCO.columns]
CTYPES = ["CD8_T", "NK", "NKT", "M1_like_Mac", "M2_like_Mac", "Classical_Mono",
          "Cancer_cell", "Treg", "N1_like_Neu", "N2_like_Neu", "B", "Fibroblast"]
CTYPES = [c for c in CTYPES if c in set(SCO.c2l_consolidated.unique())]
sections = sorted(Z.tissue.unique())

# ---------------------------------------------------------------------------
# Zone definition.
#
# Stage 03's FDR flags are kept and reported, but they are NOT what defines a zone here, for two
# reasons. (i) They give wildly unequal zone sizes - 26% of cells for MHC-II against 0.08% for
# Entpd1 and 0.00% for Cd38/Enpp1/Adora2a/Adora2b - and a Jaccard between a 26% set and a 0.08%
# set is not interpretable. (ii) BH over ~65,000 autocorrelated cells needs the most extreme cell
# to be ~20x beyond its own null expectation, which a gene detected in 0.8% of cells cannot
# reach even when it is genuinely clustered. The FDR result for the sparse genes is real, but it
# answers "is there any neighbourhood that survives genome-wide-style correction", which is not
# the question.
#
# A zone is therefore the **top 5% of Gi* z within its own section**: always defined, the same
# size for every field and section, so overlap between two zones means what it looks like. This
# is descriptive by construction. No treatment claim rests on it - those go through the exact
# relabelling test on the section, in section 4.
# ---------------------------------------------------------------------------
TOP_Q = 0.95
for k in KS:
    Zc = Zk[k]
    for f in FIELDS:
        thr = Zc.groupby("tissue")[f"z__{f}"].transform(lambda v: v.quantile(TOP_Q))
        Zc[f"ztop__{f}"] = Zc[f"z__{f}"] >= thr
    Zc["ztop__ADENO_consensus"] = Zc[[f"ztop__{f}" for f in ADENO_G]].sum(axis=1) >= 2
    Zc["ztop__ADENO_any"] = Zc[[f"ztop__{f}" for f in ADENO_G]].sum(axis=1) >= 1
    # depth-regressed twin of the consensus zone. The uncorrected one overlaps the sequencing
    # depth map (log2 OR ~2.5), and the adenosine genes get no control-gene subtraction, so this
    # is the version any claim about the zone should rest on.
    AD_D = [f + "__dreg" for f in ADENO_G if f + "__dreg" in FIELDS]
    Zc["ztop__ADENOd_consensus"] = Zc[[f"ztop__{f}" for f in AD_D]].sum(axis=1) >= 2
    Zc["ztop__ADENOd_any"] = Zc[[f"ztop__{f}" for f in AD_D]].sum(axis=1) >= 1
    Zc["hot__ADENOd_consensus"] = Zc[[f"hot__{f}" for f in AD_D]].sum(axis=1) >= 2
    Zc["hot__ADENOd_any"] = Zc[[f"hot__{f}" for f in AD_D]].sum(axis=1) >= 1
    Zc["hot__ADENO_consensus"] = Zc[[f"hot__{f}" for f in ADENO_G]].sum(axis=1) >= 2
    Zc["hot__ADENO_any"] = Zc[[f"hot__{f}" for f in ADENO_G]].sum(axis=1) >= 1
Z = Zk[K_PRIM]
ZONES = (ADENO_G + [f + "__dreg" for f in ADENO_G]
         + ["ADENO_consensus", "ADENO_any", "ADENOd_consensus", "ADENOd_any"])
ZCOL = "ztop__"      # the zone definition used for overlap, gradient and composition
print("zone sizes at k=%d (%% of cells, mean over sections):" % K_PRIM, flush=True)
_zs = {z: 100*Z[f"ztop__{z}"].mean() for z in ZONES}
print("  " + "  ".join(f"{z}={v:.1f}" for z, v in _zs.items()), flush=True)

# %% [markdown]
# ## 0. Exact-relabelling engine (unchanged from the rest of the project)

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
def _rnull(a, b, rank=False):
    x = np.r_[np.asarray(a, float), np.asarray(b, float)]
    if rank: x = stats.rankdata(x)
    k, n = len(a), len(a)+len(b); ar = np.arange(n)
    combs = list(itertools.combinations(range(n), k))
    vals = np.array([x[np.isin(ar, c)].mean() - x[~np.isin(ar, c)].mean() for c in combs])
    i0 = combs.index(tuple(range(k)))
    return np.r_[vals[i0], np.delete(vals, i0)]
def _rnull_aff(a, b):
    y = np.r_[np.asarray(a, float), np.asarray(b, float)]
    k, n = len(a), len(a)+len(b); m = n-k; ar = np.arange(n)
    combs = list(itertools.combinations(range(n), k))
    vals = np.empty(len(combs)); coef = np.empty(len(combs))
    for i, c in enumerate(combs):
        msk = np.isin(ar, c); vals[i] = y[msk].mean() - y[~msk].mean()
        j = sum(1 for q in c if q < k); coef[i] = -(j/k - (k-j)/m)
    i0 = combs.index(tuple(range(k)))
    o = np.r_[i0, np.delete(np.arange(len(combs)), i0)]
    return vals[o], coef[o]
def _p(null): return float(np.mean(np.abs(null) >= abs(null[0]) - 1e-12))
def _comb(nulls, how="mean"):
    out = nulls[0]
    for k, nb in enumerate(nulls[1:], start=2):
        out = (((out[:, None]*(k-1) + nb[None, :])/k).ravel() if how == "mean"
               else (out[:, None] - nb[None, :]).ravel())
    return out
def _comb_aff(pairs):
    V, C = pairs[0]
    for k, (vb, cb) in enumerate(pairs[1:], start=2):
        V = ((V[:, None]*(k-1) + vb[None, :])/k).ravel()
        C = ((C[:, None]*(k-1) + cb[None, :])/k).ravel()
    return V, C
def _invert(V, C, alpha=0.05, grid=1501):
    if 2.0/len(V) > alpha: return np.nan, np.nan
    est = V[0]; sp = max(np.abs(V).max(), abs(est))*3 + 1e-9
    ds = np.linspace(est-sp, est+sp, grid)
    S = V[None, :] + ds[:, None]*C[None, :]
    ok = ds[(np.abs(S) >= np.abs(S[:, :1]) - 1e-12).mean(1) > alpha]
    if not len(ok): return np.nan, np.nan
    h = ds[1]-ds[0]
    return float(ok.min()-h/2), float(ok.max()+h/2)
def effect_rows(df, col, **keys):
    out = []
    for eff, strata in EFFECTS.items():
        cc = {lab: _ab(df, col, *cell) for lab, cell in strata}
        if all(v is None for v in cc.values()): continue
        affs, rks, labs = {}, {}, []
        for lab, ab in cc.items():
            if ab is None: continue
            labs.append(lab); affs[lab] = _rnull_aff(*ab); rks[lab] = _rnull(*ab, rank=True)
            V, C = affs[lab]; lo, hi = _invert(V, C)
            out.append(dict(**keys, readout=col, effect=eff, part=lab, est=float(V[0]),
                            lo=lo, hi=hi, p=_p(V), p_rank=_p(rks[lab]), p_floor=2.0/len(V)))
        if len(labs) == 2:
            V, C = _comb_aff([affs[l] for l in labs]); lo, hi = _invert(V, C)
            out.append(dict(**keys, readout=col, effect=eff, part="pooled", est=float(V[0]),
                            lo=lo, hi=hi, p=_p(V),
                            p_rank=_p(_comb([rks[l] for l in labs], "mean")), p_floor=2.0/len(V)))
            h_, l_ = (labs[1], labs[0]) if eff.startswith("PSCA") else (labs[0], labs[1])
            d0 = _comb([affs[h_][0], affs[l_][0]], "diff")
            out.append(dict(**keys, readout=col, effect=eff, part="CARxRT", est=float(d0[0]),
                            lo=np.nan, hi=np.nan, p=_p(d0),
                            p_rank=_p(_comb([rks[h_], rks[l_]], "diff")), p_floor=2.0/len(d0)))
    return out

# %% [markdown]
# ## 1. Hot-zone overlap
#
# Jaccard and log2 odds ratio between every pair of zone-defining fields, per section.

# %%
t0 = time.time()
PAIR_FIELDS = [f for f in FIELDS if not f.endswith("__dreg")]
ov = []
for k in KS:
    Zc = Zk[k]
    for tis in sections:
        d = Zc[Zc.tissue == tis]
        allf = PAIR_FIELDS + ["ADENO_consensus", "ADENO_any",
                              "ADENOd_consensus", "ADENOd_any"]
        H = {f: d[f"{ZCOL}{f}"].to_numpy() for f in allf}
        HF = {f: d[f"hot__{f}"].to_numpy() for f in allf}
        for a, b in itertools.combinations(list(H), 2):
            A, B = H[a], H[b]; n = len(A)
            n11 = int((A & B).sum()); n10 = int((A & ~B).sum())
            n01 = int((~A & B).sum()); n00 = n - n11 - n10 - n01
            jac = n11/max(n11+n10+n01, 1)
            lor = np.log2(((n11+.5)*(n00+.5))/((n10+.5)*(n01+.5)))
            Af, Bf = HF[a], HF[b]
            f11 = int((Af & Bf).sum()); f10 = int((Af & ~Bf).sum())
            f01 = int((~Af & Bf).sum()); f00 = n - f11 - f10 - f01
            ov.append(dict(k=k, tissue=tis, a=a, b=b, jaccard=jac, log2_or=lor,
                           frac_a=A.mean(), frac_b=B.mean(), n11=n11,
                           jaccard_fdr=f11/max(f11+f10+f01, 1),
                           log2_or_fdr=np.log2(((f11+.5)*(f00+.5))/((f10+.5)*(f01+.5))),
                           frac_a_fdr=Af.mean(), frac_b_fdr=Bf.mean()))
OV = pd.DataFrame(ov).merge(MAN[["tissue", "condition", "tumor_loc", "car", "rt"]], on="tissue")
OV.to_csv(HOT/"zone_overlap.csv", index=False)
print(f"overlap done {time.time()-t0:.0f}s", flush=True)

sel = OV[(OV.k == K_PRIM) & OV.a.isin(ADENO_G) & OV.b.isin(ADENO_G)]
print(f"\nAdenosine enzyme zone overlap at k={K_PRIM} (median over {len(sections)} sections):")
print(sel.groupby(["a", "b"])[["jaccard", "log2_or"]].median().round(3).to_string(), flush=True)

key = OV[(OV.k == K_PRIM) & (OV.a == "ADENO_consensus") | (OV.k == K_PRIM) & (OV.b == "ADENO_consensus")]
print(f"\nADENO_consensus vs each readout zone (median log2 OR):")
kk = key.assign(other=np.where(key.a == "ADENO_consensus", key.b, key.a))
print(kk[kk.other.isin(["Cytotoxic_custom", "Cytotoxic_msigdb", "MHCII_custom", "MHCII_msigdb",
                        "cAMP_response", "GalphaS", "PGE2_response", "IFNg_custom",
                        "depth_log10umi"])]
      .groupby("other")[["jaccard", "log2_or"]].median().round(3).to_string(), flush=True)

# %% [markdown]
# ## 2. Distance gradient
#
# For every cell, the distance to the nearest adenosine-hot cell in its own section. Cells that
# are themselves hot get distance 0 ("in zone"). Readouts and cell-type fractions are then
# averaged per distance bin per section.

# %%
t0 = time.time()
rows = []
for k in KS:
    Zc = Zk[k]
    for tis in sections:
        m = (Zc.tissue == tis).to_numpy()
        xy = Zc.loc[m, ["x_um", "y_um"]].to_numpy()
        sub = SCO.loc[m]
        ct = sub.c2l_consolidated.to_numpy()
        for zone in ZONES:
            hot = Zc.loc[m, f"{ZCOL}{zone}"].to_numpy()
            if hot.sum() < 20: continue
            tree = cKDTree(xy[hot])
            dist, _ = tree.query(xy, k=1)
            dist[hot] = 0.0
            bi = np.digitize(dist, BINS) - 1
            for b in range(len(BINLAB)):
                sb = bi == b
                if sb.sum() < 30: continue
                rec = dict(k=k, tissue=tis, zone=zone, dist_bin=BINLAB[b], bin_i=b,
                           n_cells=int(sb.sum()), mean_dist=float(dist[sb].mean()))
                for r in READOUTS: rec[r] = float(sub[r].to_numpy()[sb].mean())
                for c in CTYPES: rec["pct_" + c] = float((ct[sb] == c).mean()*100)
                rows.append(rec)
GRAD = pd.DataFrame(rows).merge(MAN[["tissue", "condition", "tumor_loc", "car", "rt"]], on="tissue")
GRAD.to_csv(HOT/"distance_gradient.csv", index=False)
print(f"gradient done {time.time()-t0:.0f}s | {len(GRAD):,} rows", flush=True)

for _z in ("ADENO_consensus", "ADENOd_consensus"):
    gg = GRAD[(GRAD.k == K_PRIM) & (GRAD.zone == _z)]
    if not len(gg): continue
    print(f"\n--- gradient from {_z}, k={K_PRIM}, mean over sections ---")
    cols = ([r for r in _RO if r in gg] + [r + "__dreg" for r in _RO if r + "__dreg" in gg]
            + ["pct_CD8_T", "pct_NK", "pct_Treg", "pct_M2_like_Mac", "pct_Cancer_cell"])
    print(gg.groupby(["bin_i", "dist_bin"])[cols].mean().round(4).to_string(), flush=True)
g = GRAD[(GRAD.k == K_PRIM) & (GRAD.zone == "ADENO_consensus")]
print(f"\nGradient from the consensus adenosine zone, k={K_PRIM}, mean over sections:")
print(g.groupby(["bin_i", "dist_bin"])[
    [r for r in READOUTS if r in g] + ["pct_CD8_T", "pct_NK", "pct_M2_like_Mac", "pct_Cancer_cell"]
].mean().round(3).to_string(), flush=True)

# %% [markdown]
# ## 3. Composition inside each zone
#
# log2 odds ratio of every cell type inside the zone versus the rest of the same section.

# %%
comp = []
for k in KS:
    Zc = Zk[k]
    for tis in sections:
        m = (Zc.tissue == tis).to_numpy()
        ct = SCO.loc[m].c2l_consolidated.to_numpy()
        for zone in ZONES + ["depth_log10umi", "Cytotoxic_custom", "MHCII_custom", "cAMP_response"]:
            col = f"{ZCOL}{zone}"
            if col not in Zc.columns: continue
            hot = Zc.loc[m, col].to_numpy()
            if hot.sum() < 20: continue
            for c in CTYPES:
                isc = ct == c
                n11 = int((hot & isc).sum()); n10 = int((hot & ~isc).sum())
                n01 = int((~hot & isc).sum()); n00 = int((~hot & ~isc).sum())
                comp.append(dict(k=k, tissue=tis, zone=zone, cell_type=c,
                                 log2_or=np.log2(((n11+.5)*(n00+.5))/((n10+.5)*(n01+.5))),
                                 pct_in=100*n11/max(n11+n10, 1),
                                 pct_out=100*n01/max(n01+n00, 1), n_in=n11))
COMP = pd.DataFrame(comp).merge(MAN[["tissue", "condition", "tumor_loc", "car", "rt"]], on="tissue")
COMP.to_csv(HOT/"zone_composition.csv", index=False)
print(f"\nCell types inside the consensus adenosine zone (k={K_PRIM}, median log2 OR):")
for _z in ("ADENO_consensus", "ADENOd_consensus"):
    cc = COMP[(COMP.k == K_PRIM) & (COMP.zone == _z)]
    if not len(cc): continue
    print(f"--- {_z} ---")
    print(cc.groupby("cell_type")[["log2_or", "pct_in", "pct_out"]].median()
          .sort_values("log2_or", ascending=False).round(3).to_string(), flush=True)

# %% [markdown]
# ## 4. Treatment effects
#
# Section as the replicate. Hot-zone extent, zone composition, and the near-vs-far gradient
# contrast all go through the same exact-relabelling test used elsewhere in the project.

# %%
EXT = (pd.read_csv(HOT/"hotzone_summary.csv")
       .merge(MAN[["tissue", "condition", "tumor_loc", "car", "rt"]], on="tissue"))
eff = []
for k in KS:
    for f in FIELDS:
        d = EXT[(EXT.k == k) & (EXT.field == f)]
        if len(d) < 8: continue
        eff += effect_rows(d.assign(v=d.frac_hot*100), "v", k=k, metric="pct_cells_hot_FDR", field=f)
        eff += effect_rows(d.assign(v=d.sd_z), "v", k=k, metric="sd_of_z", field=f)
for k in KS:
    for zone in ["ADENO_consensus", "ADENOd_consensus", "g_Nt5e", "g_Nt5e__dreg"]:
        for c in ["CD8_T", "NK", "M1_like_Mac", "M2_like_Mac", "Cancer_cell"]:
            d = COMP[(COMP.k == k) & (COMP.zone == zone) & (COMP.cell_type == c)]
            if len(d) < 8: continue
            eff += effect_rows(d.assign(v=d.log2_or), "v", k=k,
                               metric=f"log2OR_{c}_in_zone", field=zone)
# near-minus-far contrast of each readout
NF = (GRAD[GRAD.bin_i <= 1].groupby(["k", "tissue", "zone"])[READOUTS].mean()
      - GRAD[GRAD.bin_i >= 4].groupby(["k", "tissue", "zone"])[READOUTS].mean()).reset_index()
NF = NF.merge(MAN[["tissue", "condition", "tumor_loc", "car", "rt"]], on="tissue")
NF.to_csv(HOT/"near_minus_far.csv", index=False)
for k in KS:
    for zone in ["ADENO_consensus", "ADENOd_consensus", "g_Nt5e", "g_Nt5e__dreg"]:
        d = NF[(NF.k == k) & (NF.zone == zone)]
        for r in READOUTS:
            if d[r].notna().sum() < 8: continue
            eff += effect_rows(d, r, k=k, metric="near_minus_far", field=zone)
EFF = pd.DataFrame(eff)
EFF.to_csv(HOT/"zone_effects.csv", index=False)
print(f"\n{len(EFF)} effect rows written", flush=True)
sig = EFF[(EFF.part.isin(["pooled"])) & (EFF.p < 0.05) & (EFF.k == K_PRIM)]
print(f"\nPooled effects reaching p<0.05 at k={K_PRIM} ({len(sig)}):")
if len(sig):
    print(sig.sort_values("p")[["metric", "field", "readout", "effect", "est", "lo", "hi",
                                "p", "p_rank"]].head(30).round(4).to_string(index=False), flush=True)
json.dump(dict(stage="04", status="done", n_effect_rows=int(len(EFF)), zones=ZONES,
               readouts=READOUTS, k_primary=K_PRIM), open(STATE/"04_done.json", "w"), indent=2)
print("\nSTAGE 04 ANALYSIS DONE", flush=True)
