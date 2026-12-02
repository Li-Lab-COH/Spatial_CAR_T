# %% [markdown]
# # 09 - Zone composition by condition, and the CD73 cold zone
#
# Stage 04's composition heatmap pooled all 32 sections, so it answers "what sits in each zone"
# but says nothing about treatment. This splits it by arm and, more usefully, puts the
# **exact relabelling test on every zone x cell-type combination**, so the output is what PSCA
# and RT *do* to zone composition rather than what the composition is on average.
#
# **The M1 axis.** The pooled heatmap showed M1-like macrophages at +4.2 in the MHC-II zone,
# +2.6 in the cytotoxic zone and **-2.8 in the CD73 zone**, and the cross-PCF put M1 at 0.13x
# near CD73-high cells. Two opposed territories. The question here is whether PSCA moves them.
#
# **Cold zones.** Hot and cold are defined symmetrically: top and bottom 5% of Gi* z within
# section, so they are the same size and directly comparable.
#
# **The trap on CD73-cold, and the control for it.** CD73 correlates +0.69 with sequencing depth
# uncorrected. A CD73-cold region therefore risks being a low-depth region - and low-depth
# regions are lymphocyte-rich, because lymphocytes are small and RNA-poor. That alone would
# manufacture "CD73-cold = cytotoxic-high". Two guards: the CD73 field used here is
# **depth-regressed**, and the **depth-cold zone is carried as a side-by-side control** in every
# table and figure. A result that the depth-cold zone reproduces is not a CD73 result.
#
# Outputs: `zones_by_condition/*.csv`, `figures/F09_*`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, HOT, FIG = OUT/"qc", OUT/"hotspots", OUT/"figures"
ZBC = OUT/"zones_by_condition"; ZBC.mkdir(parents=True, exist_ok=True)
K_PRIM, Q = 25, 0.05

MAN = pd.read_csv(QC/"sample_manifest.csv", dtype={"tumor_loc": str, "replicate_num": str})
Z = pd.read_parquet(HOT/f"gistar_z_k{K_PRIM}.parquet")
SCO = pd.read_parquet(QC/"cell_scores.parquet")
FIELDS = [c[3:] for c in Z.columns if c.startswith("z__")]
sections = sorted(Z.tissue.unique())

# zones: top 5% (hot) and bottom 5% (cold) of Gi* z within section - same size, comparable
ZDEF = [("CD73_hot", "g_Nt5e__dreg", "hi"), ("CD73_cold", "g_Nt5e__dreg", "lo"),
        ("MHCII_hot", "MHCII_custom", "hi"), ("MHCII_cold", "MHCII_custom", "lo"),
        ("Cytotox_hot", "Cytotoxic_custom", "hi"), ("Cytotox_cold", "Cytotoxic_custom", "lo"),
        ("IFNg_hot", "IFNg_custom", "hi"), ("cAMP_hot", "cAMP_response__dreg", "hi"),
        ("ADENOd_hot", None, "hi"),
        ("depth_hot", "depth_log10umi", "hi"), ("depth_cold", "depth_log10umi", "lo")]
ADENO_D = [f"g_{g}__dreg" for g in ["Nt5e", "Entpd1", "Cd38", "Enpp1"]]

for nm, f, side in ZDEF:
    if nm == "ADENOd_hot":
        sub = [(Z[f"z__{a}"] >= Z.groupby("tissue")[f"z__{a}"].transform(lambda v: v.quantile(1-Q)))
               for a in ADENO_D if f"z__{a}" in Z.columns]
        Z["Z_" + nm] = (np.sum(sub, axis=0) >= 2); continue
    col = f"z__{f}"
    thr = Z.groupby("tissue")[col].transform(lambda v: v.quantile(1-Q if side == "hi" else Q))
    Z["Z_" + nm] = (Z[col] >= thr) if side == "hi" else (Z[col] <= thr)
ZONES = [nm for nm, _, _ in ZDEF]
print("zone sizes (% of cells, mean over sections):",
      {nm: round(100*Z["Z_"+nm].mean(), 1) for nm in ZONES}, flush=True)

CTYPES = [c for c in ["CD8_T", "NK", "NKT", "Treg", "M1_like_Mac", "M2_like_Mac",
                      "Classical_Mono", "Cancer_cell", "N1_like_Neu", "N2_like_Neu",
                      "B", "Fibroblast"] if c in set(SCO.c2l_consolidated.unique())]
READOUTS = [r for r in ["Cytotoxic_custom", "MHCII_custom", "IFNg_custom", "cAMP_response__dreg",
                        "PGE2_response__dreg", "g_Nt5e__dreg", "SPP1_TREM2_custom"]
            if r in SCO.columns]

# %% [markdown]
# ## 0. Exact relabelling engine

# %%
EFFECTS = {"RT Tu1": [("PSCA", ("RTCyPSCA", "CyPSCA", "1")), ("TAG72", ("RTCyT72", "CyT72", "1"))],
           "RT Tu2": [("PSCA", ("RTCyPSCA", "CyPSCA", "2")), ("TAG72", ("RTCyT72", "CyT72", "2"))],
           "PSCA Tu1": [("no RT", ("CyPSCA", "CyT72", "1")), ("RT", ("RTCyPSCA", "RTCyT72", "1"))],
           "PSCA Tu2": [("no RT", ("CyPSCA", "CyT72", "2")), ("RT", ("RTCyPSCA", "RTCyT72", "2"))]}
def _ab(df, col, A, B, site):
    d = df[(df.tumor_loc.astype(str) == site) & df.condition.isin([A, B])]
    a = d.loc[d.condition == A, col].dropna().to_numpy(float)
    b = d.loc[d.condition == B, col].dropna().to_numpy(float)
    return (a, b) if len(a) >= 2 and len(b) >= 2 else None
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
        if len(labs) == 2:
            V, C = _comb_aff([affs[l] for l in labs]); lo, hi = _invert(V, C)
            out.append(dict(**keys, effect=eff, est=float(V[0]), lo=lo, hi=hi,
                            p=_p(V), p_floor=2.0/len(V)))
    return out

# %% [markdown]
# ## 1. Composition and readouts per zone per section

# %%
rows, rrows = [], []
tis_all = Z.tissue.to_numpy()
ct_all = SCO.c2l_consolidated.to_numpy()
for tis in sections:
    m = tis_all == tis
    ct = ct_all[m]
    for nm in ZONES:
        inz = Z["Z_" + nm].to_numpy()[m]
        if inz.sum() < 20: continue
        for c in CTYPES:
            isc = ct == c
            n11 = int((inz & isc).sum()); n10 = int((inz & ~isc).sum())
            n01 = int((~inz & isc).sum()); n00 = int((~inz & ~isc).sum())
            # A cell type absent from the whole section has n11 = n01 = 0, and the pseudocount
            # then returns log2(0.95/0.05) = +4.25 - which reads as MAXIMAL enrichment when it
            # means "no data". That is 25% of M1_like_Mac rows and 12.5% of Classical_Mono, and
            # it manufactured a false CAR x RT hit before being caught (2026-11-24). Absent
            # cell types get NaN and a flag; filter on `no_cells_in_section` before aggregating.
            absent = (n11 + n01) == 0
            rows.append(dict(tissue=tis, zone=nm, cell_type=c,
                             log2_or=(np.nan if absent else
                                      np.log2(((n11+.5)*(n00+.5))/((n10+.5)*(n01+.5)))),
                             no_cells_in_section=bool(absent),
                             pct_in=100*n11/max(n11+n10, 1), pct_out=100*n01/max(n01+n00, 1)))
        for r in READOUTS:
            v = SCO[r].to_numpy()[m]
            rrows.append(dict(tissue=tis, zone=nm, readout=r,
                              mean_in=float(v[inz].mean()), mean_out=float(v[~inz].mean()),
                              diff=float(v[inz].mean() - v[~inz].mean())))
COMP = pd.DataFrame(rows).merge(MAN[["tissue", "condition", "tumor_loc", "car", "rt"]], on="tissue")
RDO = pd.DataFrame(rrows).merge(MAN[["tissue", "condition", "tumor_loc", "car", "rt"]], on="tissue")
COMP.to_csv(ZBC/"zone_composition_by_section.csv", index=False)
RDO.to_csv(ZBC/"zone_readouts_by_section.csv", index=False)

print("\n=== CD73 HOT vs CD73 COLD vs the depth controls (median log2 OR over 32 sections) ===")
piv = COMP[COMP.zone.isin(["CD73_hot", "CD73_cold", "depth_hot", "depth_cold"])] \
        .pivot_table(index="cell_type", columns="zone", values="log2_or", aggfunc="median")
print(piv[["CD73_hot", "CD73_cold", "depth_hot", "depth_cold"]].round(2)
      .sort_values("CD73_cold", ascending=False).to_string(), flush=True)

print("\n=== readouts inside the CD73 cold zone vs rest of section (mean diff over sections) ===")
pr = RDO[RDO.zone.isin(["CD73_hot", "CD73_cold", "depth_cold"])] \
       .pivot_table(index="readout", columns="zone", values="diff", aggfunc="mean")
print(pr.round(4).to_string(), flush=True)

# %% [markdown]
# ## 2. Treatment effects on zone composition

# %%
eff = []
for (nm, c), d in COMP.groupby(["zone", "cell_type"]):
    if len(d) < 8: continue
    eff += effect_rows(d, "log2_or", zone=nm, cell_type=c, metric="log2OR_in_zone")
for (nm, r), d in RDO.groupby(["zone", "readout"]):
    if len(d) < 8: continue
    eff += effect_rows(d, "diff", zone=nm, cell_type=r, metric="readout_in_minus_out")
EFF = pd.DataFrame(eff); EFF.to_csv(ZBC/"zone_effects_by_condition.csv", index=False)
sig = EFF[EFF.p < 0.05].sort_values("p")
print(f"\n{len(EFF)} effect rows | {len(sig)} at p<0.05. Top 30:")
print(sig.head(30)[["metric", "zone", "cell_type", "effect", "est", "lo", "hi", "p"]]
      .round(3).to_string(index=False), flush=True)

# %% [markdown]
# ## 3. Figures

# %%
ARM_ORDER = ["NoTx", "CyT72", "CyPSCA", "RTCyT72", "RTCyPSCA"]
ARM_LAB = {"NoTx": "NoTx", "CyT72": "TAG72", "CyPSCA": "PSCA",
           "RTCyT72": "RT+TAG72", "RTCyPSCA": "RT+PSCA"}
SHOW_Z = ["MHCII_hot", "Cytotox_hot", "IFNg_hot", "cAMP_hot", "ADENOd_hot",
          "CD73_hot", "CD73_cold", "depth_hot", "depth_cold"]
NICE = {"CD73_hot": "CD73 hot", "CD73_cold": "CD73 COLD", "MHCII_hot": "MHC-II hot",
        "MHCII_cold": "MHC-II cold", "Cytotox_hot": "cytotoxic hot",
        "Cytotox_cold": "cytotoxic cold", "IFNg_hot": "IFN-γ hot", "cAMP_hot": "cAMP hot",
        "ADENOd_hot": "adenosine consensus", "depth_hot": "depth hot (control)",
        "depth_cold": "depth COLD (control)"}

# --- F09a: composition faceted by arm -----------------------------------------------------
arms = [a for a in ARM_ORDER if a in set(COMP.condition)]
fig, axs = plt.subplots(1, len(arms), figsize=(4.2*len(arms), 5.2), sharey=True)
vmax = 4.0
for ax, arm in zip(np.atleast_1d(axs), arms):
    pv = (COMP[(COMP.condition == arm) & COMP.zone.isin(SHOW_Z)]
          .pivot_table(index="cell_type", columns="zone", values="log2_or", aggfunc="median")
          .reindex(index=CTYPES, columns=SHOW_Z))
    im = ax.imshow(pv.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(SHOW_Z)))
    ax.set_xticklabels([NICE.get(z, z) for z in SHOW_Z], rotation=55, ha="right", fontsize=7.4)
    ax.set_title(ARM_LAB.get(arm, arm), fontsize=11, weight="bold")
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.0,
                        color="white" if abs(v) > vmax*0.6 else "#333")
np.atleast_1d(axs)[0].set_yticks(range(len(CTYPES)))
np.atleast_1d(axs)[0].set_yticklabels(CTYPES, fontsize=8.5)
cb = fig.colorbar(im, ax=axs, fraction=0.012, pad=0.01); cb.set_label("median log2 OR", fontsize=9)
fig.suptitle("Which cell types sit in each zone - split by treatment arm", fontsize=15,
             color="#c0392b", weight="bold", y=1.02)
fig.text(0.5, 0.975, f"log2 odds ratio, inside zone vs rest of the same section  |  k={K_PRIM}, "
                     "zones are the top (or bottom) 5% of Gi* z  |  2-8 sections per arm",
         ha="center", fontsize=8.8, color="#666")
fig.savefig(FIG/"F09a_composition_by_arm.png", dpi=175, bbox_inches="tight")
fig.savefig(FIG/"F09a_composition_by_arm.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote F09a", flush=True)

# --- F09b: treatment effects on composition ------------------------------------------------
CONTRASTS = ["PSCA Tu1", "PSCA Tu2", "RT Tu1", "RT Tu2"]
E = EFF[(EFF.metric == "log2OR_in_zone") & EFF.zone.isin(SHOW_Z)]
fig, axs = plt.subplots(1, len(CONTRASTS), figsize=(4.2*len(CONTRASTS), 5.2), sharey=True)
vm = 3.0
for ax, con in zip(np.atleast_1d(axs), CONTRASTS):
    d = E[E.effect == con]
    pv = d.pivot_table(index="cell_type", columns="zone", values="est").reindex(index=CTYPES, columns=SHOW_Z)
    pp = d.pivot_table(index="cell_type", columns="zone", values="p").reindex(index=CTYPES, columns=SHOW_Z)
    im = ax.imshow(pv.values, cmap="PuOr_r", vmin=-vm, vmax=vm, aspect="auto")
    ax.set_xticks(range(len(SHOW_Z)))
    ax.set_xticklabels([NICE.get(z, z) for z in SHOW_Z], rotation=55, ha="right", fontsize=7.4)
    ax.set_title(con, fontsize=11.5, weight="bold")
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v, q = pv.values[i, j], pp.values[i, j]
            if np.isfinite(v) and np.isfinite(q) and q < 0.05:
                ax.text(j, i, "*" if q >= 0.01 else "**", ha="center", va="center",
                        fontsize=11, color="white" if abs(v) > vm*0.6 else "#111", weight="bold")
np.atleast_1d(axs)[0].set_yticks(range(len(CTYPES)))
np.atleast_1d(axs)[0].set_yticklabels(CTYPES, fontsize=8.5)
cb = fig.colorbar(im, ax=axs, fraction=0.012, pad=0.01)
cb.set_label("effect on log2 OR in zone", fontsize=9)
fig.suptitle("What treatment does to zone composition", fontsize=15, color="#c0392b",
             weight="bold", y=1.02)
fig.text(0.5, 0.975, "exact relabelling, section as the unit, pooled over the other factor   |   "
                     "* p<0.05   ** p<0.01   |   orange = up, purple = down",
         ha="center", fontsize=8.8, color="#666")
fig.savefig(FIG/"F09b_composition_effects.png", dpi=175, bbox_inches="tight")
fig.savefig(FIG/"F09b_composition_effects.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote F09b", flush=True)

json.dump(dict(stage="09", status="done", zones=ZONES, n_effects=int(len(EFF))),
          open(OUT/"_state"/"09_done.json", "w"), indent=2)
print("\nSTAGE 09 DONE", flush=True)
