# %% [markdown]
# # 01 - Cell composition and density
#
# Stage 01. Reads `qc/cell_table.parquet` from stage 00; never touches the zarr store.
#
# **Densities, not percentages.** c2l fractions are compositional: a population can fall as a
# percentage only because another expands. The irradiated field is exactly where that bites -
# the single-cell/spatial summary already shows large NK and CD8 fraction drops at Tu1. Every
# readout here is therefore reported as **cells per mm2** as well as a fraction, with tissue
# area taken from the occupied 50 um tiles computed in stage 00.
#
# **The replicate is the section** (one animal x one site). `mouse` in obs is per-section, so
# the Tu1/Tu2 pairing runs through `replicate_num`, matching the single-cell convention
# (`mouse = arm + "_m" + rep`). `animal` is built that way here.
#
# **Annotation confidence.** Every composition result is computed for `c2l_consolidated` and
# again for `c2l_strict`, so a claim can be checked against label confidence.
#
# Outputs: `densities/composition_per_section.csv`, `densities/composition_effects.csv`,
# `densities/confidence_sensitivity.csv`, `figures/F01_*`, `_state/01_done.json`.

# %%
import warnings; warnings.filterwarnings("ignore")
import itertools, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, DENS, FIG, STATE = OUT/"qc", OUT/"densities", OUT/"figures", OUT/"_state"
for d in (DENS, FIG, STATE): d.mkdir(parents=True, exist_ok=True)
S0 = json.loads((STATE/"00_done.json").read_text())
assert S0["status"] == "done", "run stage 00 first"

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_PSCA, C_TAG72, C_NOTX, VIOLET = "#eb6834", "#2a78d6", "#898781", "#5342ba"
mpl.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "axes.titlesize": 11,
                     "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 8.8, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
                     "savefig.facecolor": "white", "pdf.fonttype": 42, "savefig.dpi": 300})
ARMS4 = ["CyPSCA", "RTCyPSCA", "CyT72", "RTCyT72"]
ARM_SHORT = {"CyPSCA": "PSCA", "RTCyPSCA": "PSCA\n+ RT", "CyT72": "TAG72", "RTCyT72": "TAG72\n+ RT", "NoTx": "untreated"}
CAR_OF = {"CyPSCA": "PSCA", "RTCyPSCA": "PSCA", "CyT72": "TAG72", "RTCyT72": "TAG72", "NoTx": "none"}
RT_OF = {"CyPSCA": False, "RTCyPSCA": True, "CyT72": False, "RTCyT72": True, "NoTx": False}
CAR_COL = {"PSCA": C_PSCA, "TAG72": C_TAG72, "none": C_NOTX}


def fmt_p(p):
    if p is None or not np.isfinite(p): return "n/a"
    return "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")

# ---- exact-relabelling engine (identical to rtAdvantage/specificCellTypeAnalysis) ----
# The replicate is the tumour section (one mouse x one site), never the cell. With 3-4 sections
# per arm x site the smallest two-sided p a single stratum can return is 2/C(n,k); two pooled
# strata of 3 v 3 give 400 relabellings and floor at 0.005. Welch t is NOT used: at this n it
# returns p < 0.05 where the distribution-free test cannot.
EFFECTS = {
    "RT Tu1":   [("PSCA", ("RTCyPSCA", "CyPSCA", "1")), ("TAG72", ("RTCyT72", "CyT72", "1"))],
    "RT Tu2":   [("PSCA", ("RTCyPSCA", "CyPSCA", "2")), ("TAG72", ("RTCyT72", "CyT72", "2"))],
    "PSCA Tu1": [("no RT", ("CyPSCA", "CyT72", "1")), ("RT", ("RTCyPSCA", "RTCyT72", "1"))],
    "PSCA Tu2": [("no RT", ("CyPSCA", "CyT72", "2")), ("RT", ("RTCyPSCA", "RTCyT72", "2"))],
}


def _ab(df, value_col, A, B, site):
    d = df[(df.tumor_loc == site) & df.condition.isin([A, B])]
    a = d.loc[d.condition == A, value_col].dropna().to_numpy(float)
    b = d.loc[d.condition == B, value_col].dropna().to_numpy(float)
    return (a, b) if len(a) >= 2 and len(b) >= 2 else None


def _rnull(a, b, rank=False, shift=0.0):
    """Exact relabelling null for mean(a - shift) - mean(b); observed value first."""
    x = np.r_[np.asarray(a, float) - shift, np.asarray(b, float)]
    if rank: x = stats.rankdata(x)
    k, n = len(a), len(a) + len(b); ar = np.arange(n)
    combs = list(itertools.combinations(range(n), k))
    vals = np.array([x[np.isin(ar, c)].mean() - x[~np.isin(ar, c)].mean() for c in combs])
    i0 = combs.index(tuple(range(k)))
    return np.r_[vals[i0], np.delete(vals, i0)]


def _rnull_aff(a, b):
    """(vals, coef): the null under shift d is vals + d * coef. Lets the CI be swept vectorised."""
    y = np.r_[np.asarray(a, float), np.asarray(b, float)]
    k, n = len(a), len(a) + len(b); m = n - k; ar = np.arange(n)
    combs = list(itertools.combinations(range(n), k))
    vals = np.empty(len(combs)); coef = np.empty(len(combs))
    for i, c in enumerate(combs):
        msk = np.isin(ar, c)
        vals[i] = y[msk].mean() - y[~msk].mean()
        j = sum(1 for q in c if q < k)
        coef[i] = -(j / k - (k - j) / m)
    i0 = combs.index(tuple(range(k)))
    o = np.r_[i0, np.delete(np.arange(len(combs)), i0)]
    return vals[o], coef[o]


def _p(null): return float(np.mean(np.abs(null) >= abs(null[0]) - 1e-12))


def _comb(nulls, how="mean"):
    out = nulls[0]
    for k, nb in enumerate(nulls[1:], start=2):
        out = (((out[:, None] * (k - 1) + nb[None, :]) / k).ravel() if how == "mean"
               else (out[:, None] - nb[None, :]).ravel())
    return out


def _comb_aff(pairs):
    V, C = pairs[0]
    for k, (vb, cb) in enumerate(pairs[1:], start=2):
        V = ((V[:, None] * (k - 1) + vb[None, :]) / k).ravel()
        C = ((C[:, None] * (k - 1) + cb[None, :]) / k).ravel()
    return V, C


def _invert(V, C, alpha=0.05, grid=1501):
    """95% CI by inverting the permutation test. NaN when the floor exceeds alpha."""
    if 2.0 / len(V) > alpha: return np.nan, np.nan
    est = V[0]; sp = max(np.abs(V).max(), abs(est)) * 3 + 1e-9
    ds = np.linspace(est - sp, est + sp, grid)
    S = V[None, :] + ds[:, None] * C[None, :]
    ok = ds[(np.abs(S) >= np.abs(S[:, :1]) - 1e-12).mean(1) > alpha]
    if not len(ok): return np.nan, np.nan
    h = ds[1] - ds[0]
    return float(ok.min() - h / 2), float(ok.max() + h / 2)


def effect_rows(df, value_col, **keys):
    """Every contrast of the plan for one readout, as tidy rows.

    An interaction can be permuted along either factor; the two share an estimate but not a
    null and can disagree, so both p values are reported (`p` and `p_alt`)."""
    out = []
    for eff, strata in EFFECTS.items():
        cells_ = {lab: _ab(df, value_col, *cell) for lab, cell in strata}
        if all(v is None for v in cells_.values()): continue
        affs, rks, labs = {}, {}, []
        for lab, ab in cells_.items():
            if ab is None: continue
            labs.append(lab)
            affs[lab] = _rnull_aff(*ab); rks[lab] = _rnull(*ab, rank=True)
            V, C = affs[lab]
            lo, hi = _invert(V, C)
            out.append(dict(**keys, readout=value_col, effect=eff, part=lab, est=float(V[0]),
                            lo=lo, hi=hi, p=_p(V), p_rank=_p(rks[lab]), p_floor=2.0 / len(V),
                            n_a=len(ab[0]), n_b=len(ab[1])))
        if len(labs) == 2:
            V, C = _comb_aff([affs[l] for l in labs]); lo, hi = _invert(V, C)
            out.append(dict(**keys, readout=value_col, effect=eff, part="pooled", est=float(V[0]),
                            lo=lo, hi=hi, p=_p(V), p_rank=_p(_comb([rks[l] for l in labs], "mean")),
                            p_floor=2.0 / len(V), n_a=np.nan, n_b=np.nan))
            h_, l_ = (labs[1], labs[0]) if eff.startswith("PSCA") else (labs[0], labs[1])
            d0 = _comb([affs[h_][0], affs[l_][0]], "diff")
            out.append(dict(**keys, readout=value_col, effect=eff, part="CARxRT", est=float(d0[0]),
                            lo=np.nan, hi=np.nan, p=_p(d0),
                            p_rank=_p(_comb([rks[h_], rks[l_]], "diff")),
                            p_floor=2.0 / len(d0), n_a=np.nan, n_b=np.nan))
    return out


def alt_axis(rows):
    """Attach each CARxRT row's p from the other permutation axis (same estimate, other null)."""
    R = pd.DataFrame(rows)
    if R.empty: return R
    ix = R[R.part == "CARxRT"].copy()
    ix["axis_partner"] = ix.effect.map({"RT Tu1": "PSCA Tu1", "PSCA Tu1": "RT Tu1",
                                        "RT Tu2": "PSCA Tu2", "PSCA Tu2": "RT Tu2"})
    key = [c for c in R.columns if c in ("readout", "cell_type", "field", "label_set", "scale_um")]
    m = ix.merge(R[R.part == "CARxRT"][key + ["effect", "p", "p_rank"]],
                 left_on=key + ["axis_partner"], right_on=key + ["effect"],
                 suffixes=("", "_alt"), how="left")
    R = R.merge(m[key + ["effect", "p_alt", "p_rank_alt"]], on=key + ["effect"], how="left")
    R["axis_disagree"] = ((R.p < 0.05) != (R.p_alt < 0.05)) & R.p_alt.notna() & (R.part == "CARxRT")
    return R

# %% [markdown]
# ## 1. Load the cell table and the section manifest

# %%
cells = pd.read_parquet(QC/"cell_table.parquet")
MAN = pd.read_csv(QC/"sample_manifest.csv", dtype={"tumor_loc": str, "replicate_num": str})
MAN["animal"] = MAN.condition.astype(str) + "_m" + MAN.replicate_num.astype(str)
for c in ("tissue", "condition", "tumor_loc", "c2l_consolidated", "c2l_strict"):
    if c in cells: cells[c] = cells[c].astype(str)
print(f"{len(cells):,} cells | {MAN.tissue.nunique()} sections")
print(MAN.groupby(["condition", "tumor_loc"]).agg(n_sections=("tissue", "size"),
      animals=("animal", lambda s: ",".join(sorted(x.split("_m")[-1] for x in s)))).to_string())
print(f"\narea {MAN.area_mm2.min():.1f}-{MAN.area_mm2.max():.1f} mm2 "
      f"({MAN.area_mm2.max() / MAN.area_mm2.min():.1f}x spread) -> density, not fraction")

# %% [markdown]
# ## 2. Composition and density per section
#
# For each label set: cells of each type per section, as a fraction of labelled cells and as
# cells per mm2 of occupied tissue.

# %%
# "Unknown" is the largest c2l label (671,434 cells, 32%). It is not a cell type.
UNASSIGNED = {"nan", "None", "", "Unassigned", "unassigned", "NA", "Other", "unknown", "Unknown"}
# labels with too few cells to carry a density, and duplicates of a finer label
TINY = {"Macrophage", "Tcell", "Monocyte", "DC"}
UNASSIGNED |= TINY


def composition(label_col):
    d = cells[~cells[label_col].isin(UNASSIGNED)]
    n = (d.groupby(["tissue", label_col], observed=True).size().rename("n_cells").reset_index()
         .rename(columns={label_col: "cell_type"}))
    tot = n.groupby("tissue").n_cells.sum().rename("n_labelled")
    n = n.merge(tot, on="tissue").merge(
        MAN[["tissue", "condition", "tumor_loc", "animal", "replicate_num", "car", "rt", "area_mm2"]], on="tissue")
    n["frac"] = n.n_cells / n.n_labelled
    n["pct"] = 100 * n.frac
    n["density_per_mm2"] = n.n_cells / n.area_mm2
    n["label_set"] = label_col
    # make absent types explicit zeros, so a density of 0 is not silently a missing row
    full = (pd.MultiIndex.from_product([n.tissue.unique(), n.cell_type.unique()], names=["tissue", "cell_type"])
            .to_frame(index=False))
    n = full.merge(n, on=["tissue", "cell_type"], how="left")
    meta = MAN.set_index("tissue")
    for c in ["condition", "tumor_loc", "animal", "replicate_num", "car", "rt", "area_mm2"]:
        n[c] = n[c].fillna(n.tissue.map(meta[c]))
    n["n_cells"] = n.n_cells.fillna(0); n["density_per_mm2"] = n.density_per_mm2.fillna(0)
    n["frac"] = n.frac.fillna(0); n["pct"] = n.pct.fillna(0); n["label_set"] = label_col
    n["n_labelled"] = n.n_labelled.fillna(n.tissue.map(n.groupby("tissue").n_cells.sum()))
    return n


COMP = pd.concat([composition(c) for c in S0["label_cols"] if c in cells], ignore_index=True)
COMP.to_csv(DENS/"composition_per_section.csv", index=False)
MAIN = COMP[COMP.label_set == "c2l_consolidated"]
print(f"{COMP.cell_type.nunique()} cell types x {COMP.tissue.nunique()} sections x "
      f"{COMP.label_set.nunique()} label sets = {len(COMP):,} rows")
print("\nmedian density (cells/mm2) by condition x site, consolidated labels:")
piv = MAIN.pivot_table(index="cell_type", columns=["tumor_loc", "condition"],
                       values="density_per_mm2", aggfunc="median")
print(piv.round(1).to_string())

# %% [markdown]
# ## 3. Fraction versus density
#
# Where the two disagree, the fraction is being driven by the rest of the compartment rather
# than by the population itself. That distinction is the whole point of this stage.

# %%
rows = []
for ct, d in MAIN.groupby("cell_type", observed=True):
    for site, ds in d.groupby("tumor_loc", observed=True):
        tr = ds[ds.condition != "NoTx"]
        if tr.empty: continue
        rt_, nort = tr[tr.rt], tr[~tr.rt]
        if len(rt_) < 2 or len(nort) < 2: continue
        rows.append(dict(cell_type=ct, tumor_loc=site,
                         d_pct=rt_.pct.mean() - nort.pct.mean(),
                         d_dens=rt_.density_per_mm2.mean() - nort.density_per_mm2.mean(),
                         ratio_pct=(rt_.pct.mean() + 1e-9) / (nort.pct.mean() + 1e-9),
                         ratio_dens=(rt_.density_per_mm2.mean() + 1e-9) / (nort.density_per_mm2.mean() + 1e-9)))
FD = pd.DataFrame(rows)
FD["disagree"] = np.sign(FD.d_pct) != np.sign(FD.d_dens)
FD.to_csv(DENS/"fraction_vs_density.csv", index=False)
print("RT - no RT (treated arms pooled); sign disagreements between % and density:")
print(FD[FD.disagree].round(2).to_string(index=False) if FD.disagree.any() else "  none")
print(f"\n{FD.disagree.sum()}/{len(FD)} cell-type x site combinations disagree in sign")

# %% [markdown]
# ## 5. Treatment contrasts
#
# The plan's order, run on density (primary) and on fraction (secondary), for both label sets.
# Nothing here is a cell-level test: each arm contributes its sections, and the smallest p the
# design can return is printed alongside every result.

# %%
eff_rows = []
for lset, dl in COMP.groupby("label_set", observed=True):
    for ct, d in dl.groupby("cell_type", observed=True):
        w = d[d.condition != "NoTx"].copy()
        if w.tumor_loc.nunique() < 1: continue
        w["log_density"] = np.log2(w.density_per_mm2 + 1.0)
        for val in ("density_per_mm2", "log_density", "pct"):
            eff_rows += effect_rows(w, val, cell_type=ct, label_set=lset)
EFF = alt_axis(eff_rows)
EFF.to_csv(DENS/"composition_effects.csv", index=False)
print(f"{len(EFF):,} effect rows | floors: {sorted(EFF.p_floor.unique())}")

MAINE = EFF[(EFF.label_set == "c2l_consolidated") & (EFF.readout == "log_density")]
hits = MAINE[(MAINE.part.isin(["pooled", "CARxRT"])) & (MAINE.p < 0.05)].copy()
hits = hits.sort_values("p")
print("\nlog2 density effects reaching p < 0.05 (consolidated labels):")
cols = ["cell_type", "effect", "part", "est", "lo", "hi", "p", "p_rank", "p_alt", "axis_disagree"]
print(hits[cols].round(3).to_string(index=False) if len(hits) else "  none")

# %% [markdown]
# ## 6. Annotation-confidence sensitivity
#
# A composition claim that only holds for one label set is a labelling result, not a biology one.

# %%
piv = (EFF[(EFF.readout == "log_density") & (EFF.part.isin(["pooled", "CARxRT"]))]
       .pivot_table(index=["cell_type", "effect", "part"], columns="label_set", values=["est", "p"]))
piv.columns = [f"{a}_{b}" for a, b in piv.columns]
if "p_c2l_consolidated" in piv and "p_c2l_strict" in piv:
    piv["agree"] = (piv.p_c2l_consolidated < 0.05) == (piv.p_c2l_strict < 0.05)
    piv["sign_agree"] = np.sign(piv.est_c2l_consolidated) == np.sign(piv.est_c2l_strict)
    piv.reset_index().to_csv(DENS/"confidence_sensitivity.csv")
    sub = piv[(piv.p_c2l_consolidated < 0.05) | (piv.p_c2l_strict < 0.05)]
    print(f"of {len(sub)} effects significant under either label set, "
          f"{int(sub.agree.sum())} agree on significance and {int(sub.sign_agree.sum())} agree on sign")
    print(sub.round(3).to_string())
else:
    piv.reset_index().to_csv(DENS/"confidence_sensitivity.csv")
    print("only one label set available")

# %% [markdown]
# ## 7. Figures

# %%
def dots(ax, d, value, title, ylab):
    xt, xl = [], []
    for si, site in enumerate(["1", "2"]):
        base = si * (len(ARMS4) + 2)
        for i, arm in enumerate(["NoTx"] + ARMS4):
            x = base + i
            y = d[(d.tumor_loc == site) & (d.condition == arm)][value].dropna()
            col = CAR_COL[CAR_OF[arm]]
            xs = x + (np.linspace(-0.16, 0.16, len(y)) if len(y) > 1 else np.zeros(len(y)))
            ax.scatter(xs, y, s=46, marker="o" if site == "1" else "s",
                       facecolor=col if RT_OF[arm] else "white", edgecolor=col, lw=1.4, zorder=3)
            if len(y): ax.plot([x - 0.3, x + 0.3], [y.mean()] * 2, color=INK, lw=1.8, zorder=4)
            xt.append(x); xl.append(ARM_SHORT[arm])
        ax.text(base + 2, 1.005, "irradiated (Tu1)" if site == "1" else "abscopal (Tu2)",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.4, color=MUTED)
    ax.axvline(len(ARMS4) + 1, color=AXIS, lw=1.0)
    ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=7.6, rotation=40, ha="right")
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=10.2, pad=14); ax.set_ylabel(ylab)


FOCUS = [c for c in MAIN.cell_type.unique()
         if any(k in str(c).lower() for k in ["mac", "mono", "nk", "cd8", "treg", "cancer", "tumor", "tumour"])][:8]
if FOCUS:
    nc = min(4, len(FOCUS)); nr = int(np.ceil(len(FOCUS) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc, 4.3 * nr), squeeze=False)
    fig.suptitle("01 - Cell density per mm2 of tissue (not percentage). One dot = one section.",
                 x=0.02, y=0.995, ha="left", fontsize=13, weight="bold")
    for ax, ct in zip(axes.ravel(), FOCUS):
        dots(ax, MAIN[MAIN.cell_type == ct], "density_per_mm2", str(ct), "cells / mm2")
    for ax in axes.ravel()[len(FOCUS):]: ax.axis("off")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"): fig.savefig(FIG/f"F01_density_by_celltype.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote F01_density_by_celltype for {len(FOCUS)} types: {FOCUS}")

fig, ax = plt.subplots(figsize=(6.4, 5.2))
ax.axhline(0, color=AXIS, lw=0.8); ax.axvline(0, color=AXIS, lw=0.8)
ax.scatter(FD.d_pct, FD.d_dens, s=44, c=np.where(FD.disagree, "#d03b3b", VIOLET),
           edgecolor="white", lw=0.7, zorder=3)
for _, r in FD[FD.disagree].iterrows():
    ax.annotate(str(r.cell_type)[:18], (r.d_pct, r.d_dens), fontsize=7, color="#d03b3b",
                xytext=(4, 3), textcoords="offset points")
ax.set_xlabel("RT - no RT, percentage points of labelled cells")
ax.set_ylabel("RT - no RT, cells per mm2")
ax.set_title("Fraction and density can disagree\nred = opposite sign", loc="left", fontsize=10.6, pad=10)
ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
for ext in ("png", "pdf"): fig.savefig(FIG/f"F01_fraction_vs_density.{ext}", bbox_inches="tight")
plt.close(fig)

# %% [markdown]
# ## 8. Save state

# %%
state = dict(stage="01", status="done",
             n_cell_types=int(COMP.cell_type.nunique()), label_sets=sorted(COMP.label_set.unique()),
             n_effect_rows=int(len(EFF)), focus_types=FOCUS,
             sign_disagreements=int(FD.disagree.sum()), n_compared=int(len(FD)),
             area_mm2_range=[float(MAN.area_mm2.min()), float(MAN.area_mm2.max())],
             outputs=["densities/composition_per_section.csv", "densities/composition_effects.csv",
                      "densities/fraction_vs_density.csv", "densities/confidence_sensitivity.csv",
                      "figures/F01_density_by_celltype.png", "figures/F01_fraction_vs_density.png"],
             note=("animal = condition + '_m' + replicate_num; obs['mouse'] is per-section and does "
                   "NOT carry the Tu1/Tu2 pairing"))
(STATE/"01_done.json").write_text(json.dumps(state, indent=2))

print("=" * 90); print("SUMMARY - report these back"); print("=" * 90)
print(f"{COMP.cell_type.nunique()} cell types, {MAN.tissue.nunique()} sections, "
      f"area {MAN.area_mm2.min():.1f}-{MAN.area_mm2.max():.1f} mm2")
print(f"fraction vs density: {FD.disagree.sum()}/{len(FD)} cell-type x site comparisons flip sign")
print(f"log2-density effects at p<0.05: {len(hits)} (of {len(MAINE[MAINE.part.isin(['pooled','CARxRT'])])} tested)")
if len(hits):
    for _, r in hits.head(12).iterrows():
        flag = "  <-- axis-fragile" if r.axis_disagree else ""
        print(f"  {str(r.cell_type)[:26]:26s} {r.effect:9s} {r.part:7s} {r.est:+6.2f} "
              f"p {r.p:.3f} rank {r.p_rank:.3f}{flag}")
print(f"\nstate -> {STATE/'01_done.json'}")
print("=" * 90)
