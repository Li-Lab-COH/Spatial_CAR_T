# %% [markdown]
# # 10 - Cross-PCF on the PSCA-favorable zones
#
# Stage 07 ran cross-PCF only on the adenosine zones. This does the same for the zones PSCA
# expands - MHC-II, cytotoxic, IFN-g - against annotated cell types, **and zone against zone**,
# which is the question the composition heatmap cannot answer: does the MHC-II zone physically
# sit on the cytotoxic zone, and does either avoid CD73 territory?
#
# The CD73 **cold** zone is included, since stage 09 found M1 macrophages (+2.2), NK (+1.2) and
# CD8 (+1.0) enriched there while the depth-cold control runs the other way (-1.2, -3.1, -2.5).
#
# Everything is split by arm. `depth_hot` is carried as the control population throughout.
#
# Outputs: `proximity/psca_zone_pcf.csv`, `proximity/psca_zone_effects.csv`, `figures/F10_*`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json, time, itertools
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import muspan as ms

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, HOT, PRX, FIG = OUT/"qc", OUT/"hotspots", OUT/"proximity", OUT/"figures"
MAX_R, STEP, WIDTH, MAXPTS, K_PRIM, Q = 200.0, 5.0, 10.0, 6000, 25, 0.05
rng = np.random.default_rng(0)

MAN = pd.read_csv(QC/"sample_manifest.csv", dtype={"tumor_loc": str, "replicate_num": str})
Z = pd.read_parquet(HOT/f"gistar_z_k{K_PRIM}.parquet")
SCO = pd.read_parquet(QC/"cell_scores.parquet")
sections = sorted(Z.tissue.unique())

ZDEF = [("MHCIIz", "MHCII_custom", "hi"), ("Cytotoxz", "Cytotoxic_custom", "hi"),
        ("IFNgz", "IFNg_custom", "hi"), ("CD73z", "g_Nt5e__dreg", "hi"),
        ("CD73cold", "g_Nt5e__dreg", "lo"), ("depthz", "depth_log10umi", "hi")]
for nm, f, side in ZDEF:
    col = f"z__{f}"
    thr = Z.groupby("tissue")[col].transform(lambda v: v.quantile(1-Q if side == "hi" else Q))
    Z["Z_" + nm] = (Z[col] >= thr) if side == "hi" else (Z[col] <= thr)
CT = ["CD8_T", "NK", "M1_like_Mac", "M2_like_Mac", "Cancer_cell", "Treg"]

PAIRS = ([("MHCIIz", c) for c in CT] + [("Cytotoxz", c) for c in ["CD8_T", "NK", "M1_like_Mac"]]
         + [("IFNgz", c) for c in ["CD8_T", "NK", "M1_like_Mac"]]
         + [("CD73cold", c) for c in ["CD8_T", "NK", "M1_like_Mac"]]
         + [("depthz", c) for c in ["CD8_T", "NK", "M1_like_Mac"]]          # control
         + [("MHCIIz", "Cytotoxz"), ("MHCIIz", "IFNgz"), ("Cytotoxz", "IFNgz"),
            ("MHCIIz", "CD73z"), ("Cytotoxz", "CD73z"), ("IFNgz", "CD73z"),
            ("CD73z", "CD73cold"), ("MHCIIz", "depthz"), ("Cytotoxz", "depthz")])

# %%
rows, t0 = [], time.time()
for si, tis in enumerate(sections):
    m = (Z.tissue == tis).to_numpy()
    xy = Z.loc[m, ["x_um", "y_um"]].to_numpy(); n = len(xy)
    ctv = SCO.loc[m].c2l_consolidated.to_numpy()
    POP = {nm: np.flatnonzero(Z.loc[m, "Z_" + nm].to_numpy()) for nm, _, _ in ZDEF}
    for c in CT: POP[c] = np.flatnonzero(ctv == c)
    d = ms.domain(tis); d.add_points(xy, "cells")
    for A, B in PAIRS:
        if len(POP.get(A, [])) < 60 or len(POP.get(B, [])) < 60: continue
        ia = POP[A] if len(POP[A]) <= MAXPTS else rng.choice(POP[A], MAXPTS, replace=False)
        ib = POP[B] if len(POP[B]) <= MAXPTS else rng.choice(POP[B], MAXPTS, replace=False)
        la = np.zeros(n, int); la[ia] = 1; d.add_labels("qa", la, add_labels_to="cells")
        lb = np.zeros(n, int); lb[ib] = 1; d.add_labels("qb", lb, add_labels_to="cells")
        try:
            r, g = ms.spatial_statistics.cross_pair_correlation_function(
                d, ms.query.query(d, ("label", "qa"), "is", 1),
                ms.query.query(d, ("label", "qb"), "is", 1),
                max_R=MAX_R, annulus_step=STEP, annulus_width=WIDTH)
        except Exception:
            continue
        for rr, gg in zip(np.asarray(r, float), np.asarray(g, float)):
            rows.append(dict(tissue=tis, A=A, B=B, r_um=float(rr), g=float(gg),
                             n_A=len(POP[A]), n_B=len(POP[B])))
    print(f"  [{si+1:>2}/{len(sections)}] {tis:<22} {time.time()-t0:>6.0f}s", flush=True)

P = pd.DataFrame(rows).merge(MAN[["tissue", "condition", "tumor_loc", "car", "rt"]], on="tissue")
P.to_csv(PRX/"psca_zone_pcf.csv", index=False)
print(f"\n{len(P):,} rows in {time.time()-t0:.0f}s", flush=True)

near = P[(P.r_um >= 0) & (P.r_um <= 25)].groupby(["tissue", "A", "B"]).g.mean().reset_index()
near = near.merge(MAN[["tissue", "condition", "tumor_loc"]], on="tissue")
near.to_csv(PRX/"psca_zone_g_near.csv", index=False)
print("\ng(0-25 um), median over all sections:")
print(near.groupby(["A", "B"]).g.median().round(3).to_string(), flush=True)

# %% treatment effects
EFFECTS = {"RT Tu1": [("PSCA", ("RTCyPSCA", "CyPSCA", "1")), ("TAG72", ("RTCyT72", "CyT72", "1"))],
           "RT Tu2": [("PSCA", ("RTCyPSCA", "CyPSCA", "2")), ("TAG72", ("RTCyT72", "CyT72", "2"))],
           "PSCA Tu1": [("no RT", ("CyPSCA", "CyT72", "1")), ("RT", ("RTCyPSCA", "RTCyT72", "1"))],
           "PSCA Tu2": [("no RT", ("CyPSCA", "CyT72", "2")), ("RT", ("RTCyPSCA", "RTCyT72", "2"))]}
def _ab(df, col, A, B, site):
    dd = df[(df.tumor_loc.astype(str) == site) & df.condition.isin([A, B])]
    a = dd.loc[dd.condition == A, col].dropna().to_numpy(float)
    b = dd.loc[dd.condition == B, col].dropna().to_numpy(float)
    return (a, b) if len(a) >= 2 and len(b) >= 2 else None
def _aff(a, b):
    y = np.r_[a, b]; k, n = len(a), len(a)+len(b); mm = n-k; ar = np.arange(n)
    combs = list(itertools.combinations(range(n), k))
    v = np.empty(len(combs)); c_ = np.empty(len(combs))
    for i, cb in enumerate(combs):
        msk = np.isin(ar, cb); v[i] = y[msk].mean() - y[~msk].mean()
        j = sum(1 for q in cb if q < k); c_[i] = -(j/k - (k-j)/mm)
    i0 = combs.index(tuple(range(k)))
    o = np.r_[i0, np.delete(np.arange(len(combs)), i0)]
    return v[o], c_[o]
def _p(v): return float(np.mean(np.abs(v) >= abs(v[0]) - 1e-12))
def _cmb(ps):
    V, C = ps[0]
    for k, (vb, cb) in enumerate(ps[1:], start=2):
        V = ((V[:, None]*(k-1)+vb[None, :])/k).ravel(); C = ((C[:, None]*(k-1)+cb[None, :])/k).ravel()
    return V, C
def _inv(V, C, alpha=0.05, grid=1201):
    if 2.0/len(V) > alpha: return np.nan, np.nan
    est = V[0]; sp = max(np.abs(V).max(), abs(est))*3+1e-9
    ds = np.linspace(est-sp, est+sp, grid); S = V[None, :]+ds[:, None]*C[None, :]
    ok = ds[(np.abs(S) >= np.abs(S[:, :1])-1e-12).mean(1) > alpha]
    if not len(ok): return np.nan, np.nan
    h = ds[1]-ds[0]; return float(ok.min()-h/2), float(ok.max()+h/2)
eff = []
for (A, B), dd in near.groupby(["A", "B"]):
    for e, strata in EFFECTS.items():
        cc = [(_ab(dd, "g", *cell)) for _, cell in strata]
        cc = [x for x in cc if x is not None]
        if len(cc) != 2: continue
        V, C = _cmb([_aff(*x) for x in cc]); lo, hi = _inv(V, C)
        eff.append(dict(pair=f"{A} x {B}", A=A, B=B, effect=e, est=float(V[0]),
                        lo=lo, hi=hi, p=_p(V), p_floor=2.0/len(V)))
E = pd.DataFrame(eff); E.to_csv(PRX/"psca_zone_effects.csv", index=False)
sig = E[E.p < 0.05].sort_values("p")
print(f"\n{len(E)} effects | {len(sig)} at p<0.05:")
print(sig.head(25)[["pair", "effect", "est", "lo", "hi", "p"]].round(3).to_string(index=False), flush=True)

# %% figures
ARM_COL = {"NoTx": "#8d8d8d", "CyPSCA": "#1f77b4", "CyT72": "#17becf",
           "RTCyPSCA": "#d62728", "RTCyT72": "#ff7f0e"}
ARM_LAB = {"NoTx": "NoTx", "CyPSCA": "PSCA", "CyT72": "TAG72",
           "RTCyPSCA": "RT+PSCA", "RTCyT72": "RT+TAG72"}
def panels(pairs, fname, title, sub):
    pairs = [p for p in pairs if ((P.A == p[0]) & (P.B == p[1])).any()]
    if not pairs: return
    nc = min(4, len(pairs)); nr = int(np.ceil(len(pairs)/nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.7*nc, 3.5*nr), squeeze=False)
    for ax, (A, B) in zip(axs.ravel(), pairs):
        d0 = P[(P.A == A) & (P.B == B)]
        for cond, s in d0.groupby("condition"):
            m = s.groupby("r_um").g.mean(); se = s.groupby("r_um").g.sem()
            ax.plot(m.index, m.values, lw=1.7, color=ARM_COL.get(cond, "k"),
                    label=ARM_LAB.get(cond, cond))
            ax.fill_between(m.index, m-se, m+se, color=ARM_COL.get(cond, "k"), alpha=0.12, lw=0)
        ax.axhline(1, color="#555", ls="--", lw=0.8)
        ax.set_title(f"{A}  x  {B}", fontsize=10)
        ax.grid(alpha=0.18, lw=0.5); ax.tick_params(labelsize=8)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axs.ravel()[0].legend(frameon=False, fontsize=7.5)
    for ax in axs.ravel()[len(pairs):]: ax.axis("off")
    fig.supxlabel("r (µm)", fontsize=10); fig.supylabel("cross-PCF  g(r)", fontsize=10)
    fig.suptitle(title, fontsize=14, color="#c0392b", weight="bold", y=1.0)
    fig.text(0.5, 0.963, sub, ha="center", fontsize=8.6, color="#666")
    fig.tight_layout(rect=[0.012, 0.012, 1, 0.945])
    fig.savefig(FIG/f"{fname}.png", dpi=175, bbox_inches="tight")
    fig.savefig(FIG/f"{fname}.pdf", bbox_inches="tight"); plt.close(fig)
    print(f"wrote {fname}", flush=True)

panels([("MHCIIz", c) for c in CT], "F10a_mhcii_zone_celltypes",
       "MHC-II zone and annotated cell types",
       "g<1 at short r = exclusion. Compare against the depthz rows in F10c.")
panels([("Cytotoxz", c) for c in ["CD8_T", "NK", "M1_like_Mac"]]
       + [("IFNgz", c) for c in ["CD8_T", "NK", "M1_like_Mac"]],
       "F10b_cytotox_ifng_zone_celltypes",
       "Cytotoxic and IFN-γ zones vs cell types", "")
panels([("CD73cold", c) for c in ["CD8_T", "NK", "M1_like_Mac"]]
       + [("depthz", c) for c in ["CD8_T", "NK", "M1_like_Mac"]],
       "F10c_cd73cold_vs_depth_control",
       "CD73 COLD zone vs the sequencing-depth control",
       "top row = CD73 cold, bottom row = depth hot (control). If they match, it is depth.")
panels([("MHCIIz", "Cytotoxz"), ("MHCIIz", "IFNgz"), ("Cytotoxz", "IFNgz"),
        ("MHCIIz", "CD73z"), ("Cytotoxz", "CD73z"), ("IFNgz", "CD73z"),
        ("CD73z", "CD73cold"), ("MHCIIz", "depthz")],
       "F10d_zone_vs_zone", "Do the zones sit on each other?",
       "zone x zone cross-PCF. g>1 = the two zones overlap or abut; g<1 = they exclude.")

json.dump(dict(stage="10", status="done", n_rows=int(len(P)), n_effects=int(len(E))),
          open(OUT/"_state"/"10_done.json", "w"), indent=2)
print("\nSTAGE 10 DONE", flush=True)
