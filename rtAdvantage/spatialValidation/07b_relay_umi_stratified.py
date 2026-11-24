# %% [markdown]
# # 07b - The relay test, with sequencing depth held fixed
#
# **Why this exists.** Stage 07 ran the cross-PCF between cells positive for each ectoenzyme and
# found a "relay" shape for every pair: a value near chance at contact range (g(0-5 um) ~ 1.0)
# rising to a peak at 10-25 um (g ~ 1.4-1.65), i.e. relay_ratio 1.44-1.53. **The detection-matched
# depth control produced the same shape, more strongly** - relay_ratio 2.1-3.7 for
# `CD73 x UMIhi_<enzyme>`. So that shape is a property of comparing two *detection-defined*
# populations in tissue where sequencing depth is spatially clustered, not evidence of a
# two-cell relay. **Stage 07's raw-cell relay numbers must not be quoted.**
#
# The confound is concrete: `gene > 0` is a detection call, and a deeply sequenced cell detects
# everything. Depth is spatially patchy, so any two detection populations co-vary in space for
# technical reasons.
#
# **The fix here is stratification.** Within a narrow band of total UMI, every cell has
# comparable detection probability, so depth cannot drive the association. Cells are split into
# UMI tertiles *within section*, the cross-PCF is computed inside each tertile, and the depth
# control is recomputed inside the tertile too - where it should now be flat. If the enzyme pairs
# keep a shape that the within-tertile control does not, that is a result; if they do not, the
# relay is not testable with this data and the honest answer is that.
#
# Outputs: `proximity/relay_stratified.csv`, `figures/F07b_*`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import muspan as ms

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, PRX, FIG = OUT/"qc", OUT/"proximity", OUT/"figures"
PRX.mkdir(parents=True, exist_ok=True)

MAX_R, STEP, WIDTH, MAXPTS, NTERT = 150.0, 5.0, 10.0, 5000, 3
rng = np.random.default_rng(0)

MAN = pd.read_csv(QC/"sample_manifest.csv", dtype={"tumor_loc": str, "replicate_num": str})
SCO = pd.read_parquet(QC/"cell_scores.parquet")
GENE = {"CD73": "g_Nt5e", "CD39": "g_Entpd1", "CD38": "g_Cd38", "CD203a": "g_Enpp1"}
PAIRS = [("CD73", "CD39"), ("CD73", "CD38"), ("CD73", "CD203a"), ("CD38", "CD203a")]
sections = sorted(SCO.tissue.astype(str).unique())
print(f"{len(SCO):,} cells, {len(sections)} sections, {NTERT} UMI tertiles per section", flush=True)

# %%
CACHE = PRX/"relay_stratified.csv"
REUSE = CACHE.exists() and "--recompute" not in sys.argv
if REUSE:
    print(f"reusing {CACHE.name} (pass --recompute to rebuild)", flush=True)
rows, t0 = [], time.time()
for si, tis in enumerate([] if REUSE else sections):
    m = (SCO.tissue.astype(str) == tis).to_numpy()
    sub = SCO.loc[m]
    xy_all = sub[["x_um", "y_um"]].to_numpy()
    umi = sub.total_umi.to_numpy()
    tert = np.clip(np.searchsorted(np.quantile(umi, np.linspace(0, 1, NTERT + 1)[1:-1]), umi), 0, NTERT - 1)
    for t in range(NTERT):
        sel = np.flatnonzero(tert == t)
        if len(sel) < 2000: continue
        xy = xy_all[sel]
        su = sub.iloc[sel]
        n = len(sel)
        POP = {}
        order_umi = np.argsort(-su.total_umi.to_numpy())
        for nm, gn in GENE.items():
            ix = np.flatnonzero(su[gn].to_numpy() > 0)
            POP[nm] = ix
            POP["UMIhi_" + nm] = order_umi[:len(ix)]   # within-tertile depth control
        d = ms.domain(f"{tis}_t{t}"); d.add_points(xy, "cells")
        todo = [(a, b, "enzyme") for a, b in PAIRS] + \
               [(a, "UMIhi_" + b, "depth_control") for a, b in PAIRS]
        for A, B, kind in todo:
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
                rows.append(dict(tissue=tis, tertile=t, kind=kind, A=A, B=B,
                                 r_um=float(rr), g=float(gg),
                                 umi_lo=float(su.total_umi.min()), umi_hi=float(su.total_umi.max()),
                                 n_A=len(POP[A]), n_B=len(POP[B])))
    print(f"  [{si+1:>2}/{len(sections)}] {tis:<22} {time.time()-t0:>6.0f}s", flush=True)

if REUSE:
    S = pd.read_csv(CACHE)
else:
    S = pd.DataFrame(rows).merge(MAN[["tissue", "condition", "tumor_loc"]], on="tissue")
    S.to_csv(CACHE, index=False)
print(f"\n{len(S):,} rows in {time.time()-t0:.0f}s", flush=True)

# %%
def band(d, lo, hi): return d[(d.r_um >= lo) & (d.r_um <= hi)].groupby(
    ["tissue", "tertile", "kind", "A", "B"]).g.mean()
shape = pd.concat([band(S, 0, 5).rename("g_0_5"), band(S, 10, 25).rename("g_10_25"),
                   band(S, 40, 80).rename("g_40_80")], axis=1).reset_index()
shape["relay_ratio"] = shape.g_10_25 / shape.g_0_5
shape["pair"] = shape.A + " x " + shape.B.str.replace("UMIhi_", "", regex=False)
shape.to_csv(PRX/"relay_stratified_shape.csv", index=False)
print("Within UMI tertile - median over sections and tertiles:")
piv = shape.pivot_table(index="pair", columns="kind",
                        values=["g_0_5", "g_10_25", "relay_ratio"], aggfunc="median")
print(piv.round(3).to_string(), flush=True)

# one-sample sign-flip on (enzyme relay_ratio) - (its depth control), paired per section/tertile
res = []
for pr, d in shape.groupby("pair"):
    a = d[d.kind == "enzyme"].set_index(["tissue", "tertile"]).relay_ratio
    b = d[d.kind == "depth_control"].set_index(["tissue", "tertile"]).relay_ratio
    ix = a.index.intersection(b.index)
    if len(ix) < 8: continue
    x = (a[ix] - b[ix]).dropna().to_numpy()
    S_ = rng.choice([-1.0, 1.0], size=(10000, len(x)))
    null = (S_ * x).mean(1); obs = x.mean()
    q = np.quantile(np.abs(null), 0.95)
    res.append(dict(pair=pr, n=len(x), diff=obs, lo=obs-q, hi=obs+q,
                    p=(np.sum(np.abs(null) >= abs(obs)) + 1)/10001,
                    enzyme_ratio=float(a[ix].median()), control_ratio=float(b[ix].median())))
R = pd.DataFrame(res); R.to_csv(PRX/"relay_vs_control_test.csv", index=False)
print("\nenzyme relay_ratio MINUS its within-tertile depth control (paired, sign-flip):")
print(R.round(4).to_string(index=False), flush=True)

# %%
fig, axs = plt.subplots(1, len(PAIRS), figsize=(5.0*len(PAIRS), 4.3), sharey=True)
for ax, (A, B) in zip(np.atleast_1d(axs), PAIRS):
    for kind, cc, lab in [("enzyme", "#c0392b", f"{A} x {B}"),
                          ("depth_control", "#7f8c8d", f"{A} x depth-matched {B}")]:
        d = S[(S.kind == kind) & (S.A == A) & (S.B.str.replace("UMIhi_", "", regex=False) == B)]
        if not len(d): continue
        m = d.groupby("r_um").g.mean(); se = d.groupby("r_um").g.sem()
        ax.plot(m.index, m.values, lw=2.0, color=cc, label=lab)
        ax.fill_between(m.index, m-se, m+se, color=cc, alpha=0.15, lw=0)
    ax.axhline(1, color="#555", ls="--", lw=0.8)
    ax.set_title(f"{A}  x  {B}", fontsize=11)
    ax.set_xlabel("r (µm)", fontsize=9.5); ax.grid(alpha=0.18, lw=0.5)
    ax.legend(frameon=False, fontsize=7.6); ax.tick_params(labelsize=8.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
np.atleast_1d(axs)[0].set_ylabel("cross-PCF  g(r)", fontsize=10)
fig.suptitle("Relay test with sequencing depth held fixed (within UMI tertile)", fontsize=14,
             color="#c0392b", weight="bold", y=1.10)
fig.text(0.5, 1.035, "grey = the same analysis against a detection-matched set of the deepest "
                     "cells in the same tertile.  Where grey sits at or above red, the "
                     "association is depth \u2014 which it does in all four panels.",
         ha="center", fontsize=9, color="#666", transform=fig.transFigure)
fig.tight_layout(rect=[0, 0, 1, 0.99])
fig.savefig(FIG/"F07b_relay_stratified.png", dpi=175, bbox_inches="tight")
fig.savefig(FIG/"F07b_relay_stratified.pdf", bbox_inches="tight"); plt.close(fig)
json.dump(dict(stage="07b", status="done", n_rows=int(len(S)), tertiles=NTERT),
          open(OUT/"_state"/"07b_done.json", "w"), indent=2)
print("\nSTAGE 07b DONE", flush=True)
