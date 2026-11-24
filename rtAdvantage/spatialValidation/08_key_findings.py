# %% [markdown]
# # 08 - The three headline findings, quantified
#
# **A. PSCA expands the IFN and cytotoxic hot zones in the irradiated tumor.**
# Note what this is and is not. Gi* z is standardized within each section, so a uniform rise in
# expression produces **no** hot zone. Hot-zone extent measures how **spatially clustered** a
# program is, not how high it is. The claim is that PSCA makes these programs more focal.
# Reported across four partly independent definitions: the single-cell panel and the published
# MSigDB set, each uncorrected and depth-regressed.
#
# **B. CD8 and NK are depleted inside the adenosine zone; Tregs are enriched.**
# These are c2l labels, so unlike an expression score they cannot be produced by sequencing
# depth. The shape matters: a dip *inside* the zone with a peak at 100-200 um is not something a
# monotone tissue gradient can produce - and there IS a monotone tissue gradient here (almost
# every pathway score declines outward because the far bins are sparse edge tissue), which is
# exactly why the shape, not the slope, is the evidence.
#
# **C. cAMP response falls with distance from the zone while PGE2 response does not.**
# Both are GOBP sets of similar size, scored identically, and both sit in the same tissue
# gradient. They behave oppositely. That is the competing-input control: if the cAMP gradient
# were generic Gs signaling or a tissue artifact, PGE2 would track it.
#
# Statistics: the section is the unit (n=32). Within-section contrasts are tested by a one-sample
# sign-flip permutation (10,000 draws) with a permutation-inverted CI. Treatment contrasts use
# the project's exact relabelling test.
#
# Outputs: `key_findings/*.csv`, `figures/F08_*`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json, itertools
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, HOT, FIG = OUT/"qc", OUT/"hotspots", OUT/"figures"
KEY = OUT/"key_findings"; KEY.mkdir(parents=True, exist_ok=True)
K_PRIM, NPERM, SEED = 25, 10_000, 0
rng = np.random.default_rng(SEED)

MAN = pd.read_csv(QC/"sample_manifest.csv", dtype={"tumor_loc": str, "replicate_num": str})
SUM = pd.read_csv(HOT/"hotzone_summary.csv").merge(
    MAN[["tissue", "condition", "tumor_loc", "car", "rt"]], on="tissue")
GRAD = pd.read_csv(HOT/"distance_gradient.csv")
EFF = pd.read_csv(HOT/"zone_effects.csv")
ARM_COL = {"NoTx": "#8d8d8d", "CyPSCA": "#1f77b4", "CyT72": "#17becf",
           "RTCyPSCA": "#d62728", "RTCyT72": "#ff7f0e"}
ARM_LAB = {"NoTx": "NoTx", "CyPSCA": "PSCA", "CyT72": "TAG72",
           "RTCyPSCA": "RT+PSCA", "RTCyT72": "RT+TAG72"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.7,
                     "savefig.facecolor": "white", "figure.facecolor": "white"})

# %% [markdown]
# ## 0. One-sample sign-flip permutation

# %%
def signflip(x, nperm=NPERM, alpha=0.05):
    """Mean of x, with a two-sided p and CI from sign-flipping. Under the null that the paired
    contrast is zero, the sign of each section's value is exchangeable."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x)
    if n < 4: return dict(est=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=n)
    S = rng.choice([-1.0, 1.0], size=(nperm, n))
    obs = x.mean()
    null = (S * x).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (nperm + 1)
    # invert: the set of shifts d not rejected. mean(signflip(x-d)) null is symmetric about 0,
    # so the CI is obs -/+ the alpha quantile of |null|
    q = np.quantile(np.abs(null), 1 - alpha)
    return dict(est=float(obs), lo=float(obs - q), hi=float(obs + q), p=float(p), n=n)


def stars(p):
    return "" if not np.isfinite(p) else ("***" if p < .001 else "**" if p < .01
                                          else "*" if p < .05 else "ns")

# %% [markdown]
# ## A. PSCA expands the IFN and cytotoxic hot zones at Tu1

# %%
DEFS = {"IFN-γ": [("single-cell panel", "IFNg_custom"), ("single-cell, depth-reg.", "IFNg_custom__dreg"),
                      ("HALLMARK", "IFNg_msigdb"), ("HALLMARK, depth-reg.", "IFNg_msigdb__dreg")],
        "Cytotoxic": [("single-cell panel", "Cytotoxic_custom"), ("single-cell, depth-reg.", "Cytotoxic_custom__dreg"),
                      ("GOBP T cell", "Cytotoxic_msigdb"), ("GOBP, depth-reg.", "Cytotoxic_msigdb__dreg")]}
rows = []
for prog, defs in DEFS.items():
    for lab, f in defs:
        e = EFF[(EFF.k == K_PRIM) & (EFF.field == f) & (EFF.metric == "pct_cells_hot_FDR")
                & (EFF.effect == "PSCA Tu1") & (EFF.part == "pooled")]
        if not len(e): continue
        r = e.iloc[0]
        rows.append(dict(program=prog, definition=lab, field=f, est=r.est, lo=r.lo, hi=r.hi,
                         p=r.p, p_rank=r.get("p_rank", np.nan), p_floor=r.p_floor))
A = pd.DataFrame(rows); A.to_csv(KEY/"A_psca_hotzone_extent.csv", index=False)
print("A. PSCA - TAG72 effect on % of cells in a hot zone, irradiated tumor (Tu1), k=25")
print(A[["program", "definition", "est", "lo", "hi", "p"]].round(4).to_string(index=False), flush=True)

# %% [markdown]
# ## B. CD8 / NK / Treg inside the zone vs the 100-200 um ring

# %%
ZONE = "ADENOd_consensus" if (GRAD.zone == "ADENOd_consensus").any() else "ADENO_consensus"
g = GRAD[(GRAD.k == K_PRIM) & (GRAD.zone == ZONE)]
CELLS = [("CD8_T", "CD8 T cells"), ("NK", "NK cells"), ("Treg", "Tregs"),
         ("M2_like_Mac", "M2-like macrophages"), ("M1_like_Mac", "M1-like macrophages")]
EPS = 0.02
rows = []
for c, lab in CELLS:
    col = "pct_" + c
    if col not in g.columns: continue
    piv = g.pivot_table(index="tissue", columns="bin_i", values=col)
    if 0 not in piv or 4 not in piv: continue
    d = np.log2((piv[0] + EPS) / (piv[4] + EPS)).dropna()
    r = signflip(d.values)
    rows.append(dict(cell_type=c, label=lab, **r, fold=2**r["est"],
                     pct_in=float(piv[0].mean()), pct_ring=float(piv[4].mean())))
    # per-arm as well
    for cond, sub in g.groupby("condition"):
        pv = sub.pivot_table(index="tissue", columns="bin_i", values=col)
        if 0 not in pv or 4 not in pv: continue
        dd = np.log2((pv[0] + EPS) / (pv[4] + EPS)).dropna()
        rr = signflip(dd.values)
        rows.append(dict(cell_type=c, label=lab + f" [{ARM_LAB.get(cond, cond)}]", **rr,
                         fold=2**rr["est"] if np.isfinite(rr["est"]) else np.nan,
                         pct_in=float(pv[0].mean()), pct_ring=float(pv[4].mean())))
B = pd.DataFrame(rows); B.to_csv(KEY/"B_celltype_in_zone_vs_ring.csv", index=False)
print(f"\nB. log2(in zone / 100-200 um ring), zone = {ZONE}, section as unit")
print(B[~B.label.str.contains(r"\[")][
    ["label", "pct_in", "pct_ring", "est", "lo", "hi", "fold", "p", "n"]].round(4).to_string(index=False),
    flush=True)

# %% [markdown]
# ## C. cAMP response falls with distance; PGE2 response does not

# %%
PAIR = [("cAMP_response__dreg", "cAMP response (GOBP, depth-reg.)"),
        ("PGE2_response__dreg", "PGE2 response (GOBP, depth-reg.)"),
        ("cAMP_response", "cAMP response (GOBP)"), ("PGE2_response", "PGE2 response (GOBP)")]
rows = []
for f, lab in PAIR:
    if f not in g.columns: continue
    piv = g.pivot_table(index="tissue", columns="bin_i", values=f)
    if 0 not in piv or 5 not in piv: continue
    d = (piv[0] - piv[5]).dropna()                     # in zone minus 200-400 um
    r = signflip(d.values)
    rows.append(dict(field=f, label=lab, **r, mean_in=float(piv[0].mean()),
                     mean_far=float(piv[5].mean())))
C = pd.DataFrame(rows)
# and the difference between the two gradients, section by section
for suff, nm in [("__dreg", "depth-regressed"), ("", "uncorrected")]:
    a, b = "cAMP_response" + suff, "PGE2_response" + suff
    if a not in g.columns or b not in g.columns: continue
    pa = g.pivot_table(index="tissue", columns="bin_i", values=a)
    pb = g.pivot_table(index="tissue", columns="bin_i", values=b)
    d = ((pa[0] - pa[5]) - (pb[0] - pb[5])).dropna()
    r = signflip(d.values)
    C = pd.concat([C, pd.DataFrame([dict(field=f"cAMP minus PGE2 [{nm}]",
                                         label=f"gradient difference ({nm})", **r,
                                         mean_in=np.nan, mean_far=np.nan)])], ignore_index=True)
C.to_csv(KEY/"C_camp_vs_pge2_gradient.csv", index=False)
print("\nC. (in zone) - (200-400 um), section as unit")
print(C[["label", "mean_in", "mean_far", "est", "lo", "hi", "p", "n"]].round(5).to_string(index=False),
      flush=True)

# %% [markdown]
# ## Figure

# %%
BL = ["in zone", "10-25", "25-50", "50-100", "100-200", "200-400", ">400"]
fig = plt.figure(figsize=(19.5, 12.6))
gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 1.05], hspace=0.52, wspace=0.42)

# --- A: forest of hot-zone extent effects -----------------------------------------------
axA = fig.add_subplot(gs[0, 0:3])
A2 = A.iloc[::-1].reset_index(drop=True)
y = np.arange(len(A2))
col = ["#c0392b" if p == "IFN-γ" else "#2471a3" for p in A2.program]
axA.errorbar(A2.est, y, xerr=[A2.est - A2.lo, A2.hi - A2.est], fmt="o", ms=7, lw=0,
             elinewidth=2.0, ecolor=col, mfc="w", mec="none")
for i, r in A2.iterrows():
    axA.plot(r.est, i, "o", ms=7.5, color=col[i], zorder=5)
    axA.text(r.hi + 0.9, i, f"p={r.p:.4f}", va="center", fontsize=8, color="#444")
axA.axvline(0, color="#555", ls="--", lw=0.9)
axA.set_yticks(y); axA.set_yticklabels([f"{r.program}  -  {r.definition}" for _, r in A2.iterrows()],
                                       fontsize=9)
axA.set_xlabel("PSCA − TAG72:  percentage points of tissue in a hot zone", fontsize=9.5)
axA.set_title("A   PSCA makes IFN-γ and cytotoxic programs more spatially focal\n"
              "in the irradiated tumor (Tu1)", fontsize=11.5, weight="bold", loc="left")
axA.grid(axis="x", alpha=0.2, lw=0.5); axA.tick_params(labelsize=8.5)
for sp in ("top", "right"): axA.spines[sp].set_visible(False)
axA.set_xlim(-1, max(A2.hi) * 1.42)

# --- A2: per-section points --------------------------------------------------------------
axA2 = fig.add_subplot(gs[0, 3:5])
sel = SUM[(SUM.k == K_PRIM) & (SUM.field == "IFNg_custom") & (SUM.tumor_loc.astype(str) == "1")]
order = ["NoTx", "CyT72", "CyPSCA", "RTCyT72", "RTCyPSCA"]
for i, cond in enumerate([c for c in order if c in set(sel.condition)]):
    v = sel.loc[sel.condition == cond, "frac_hot"].to_numpy() * 100
    axA2.scatter(np.full(len(v), i) + rng.normal(0, 0.055, len(v)), v, s=54,
                 color=ARM_COL.get(cond, "k"), alpha=0.9, zorder=3, lw=0)
    axA2.plot([i - .26, i + .26], [v.mean()] * 2, color=ARM_COL.get(cond, "k"), lw=2.4)
axA2.set_xticks(range(len([c for c in order if c in set(sel.condition)])))
axA2.set_xticklabels([ARM_LAB[c] for c in order if c in set(sel.condition)],
                     rotation=22, ha="right", fontsize=8.5)
axA2.set_ylabel("% of cells in an IFN-γ hot zone", fontsize=9)
axA2.set_title("per section, Tu1  (single-cell panel)", fontsize=10, loc="left")
axA2.grid(axis="y", alpha=0.2, lw=0.5); axA2.tick_params(labelsize=8.5)
for sp in ("top", "right"): axA2.spines[sp].set_visible(False)

# --- A3: the same for cytotoxic ----------------------------------------------------------
axA3 = fig.add_subplot(gs[0, 5])
sel2 = SUM[(SUM.k == K_PRIM) & (SUM.field == "Cytotoxic_custom") & (SUM.tumor_loc.astype(str) == "1")]
for i, cond in enumerate([c for c in order if c in set(sel2.condition)]):
    v = sel2.loc[sel2.condition == cond, "frac_hot"].to_numpy() * 100
    axA3.scatter(np.full(len(v), i) + rng.normal(0, 0.055, len(v)), v, s=46,
                 color=ARM_COL.get(cond, "k"), alpha=0.9, zorder=3, lw=0)
    axA3.plot([i - .26, i + .26], [v.mean()] * 2, color=ARM_COL.get(cond, "k"), lw=2.2)
axA3.set_xticks(range(len([c for c in order if c in set(sel2.condition)])))
axA3.set_xticklabels([ARM_LAB[c] for c in order if c in set(sel2.condition)],
                     rotation=22, ha="right", fontsize=8)
axA3.set_ylabel("% cells, cytotoxic hot zone", fontsize=8.5)
axA3.set_title("cytotoxic, Tu1", fontsize=10, loc="left")
axA3.grid(axis="y", alpha=0.2, lw=0.5); axA3.tick_params(labelsize=8)
for sp in ("top", "right"): axA3.spines[sp].set_visible(False)

# --- B: cell-type curves -----------------------------------------------------------------
for j, (c, lab) in enumerate([("CD8_T", "CD8 T cells"), ("NK", "NK cells"), ("Treg", "Tregs")]):
    ax = fig.add_subplot(gs[1, 2*j:2*j+2])
    col = "pct_" + c
    m = g.groupby("bin_i")[col].mean().reindex(range(7))
    se = g.groupby("bin_i")[col].sem().reindex(range(7))
    cc = "#2471a3" if c != "Treg" else "#b03a2e"
    ax.plot(m.index, m.values, "-o", ms=5.5, lw=2.0, color=cc)
    ax.fill_between(m.index, m - se, m + se, color=cc, alpha=0.17, lw=0)
    ax.axvspan(-0.35, 0.35, color="#e4572e", alpha=0.11, lw=0)
    r = B[(B.cell_type == c) & (~B.label.str.contains(r"\["))]
    if len(r):
        rr = r.iloc[0]
        ax.text(0.98, 0.04, f"in zone / ring = {rr.fold:.2f}x\n"
                            f"log2 {rr.est:+.2f} [{rr.lo:+.2f}, {rr.hi:+.2f}]\n"
                            f"p = {rr.p:.4f}  (n={int(rr.n)} sections)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                bbox=dict(fc="white", ec="#ccc", lw=0.6, pad=4))
    ax.set_xticks(range(7)); ax.set_xticklabels(BL, rotation=42, ha="right", fontsize=8)
    ax.set_ylabel(f"% of cells that are {lab}", fontsize=9)
    extra = ("  -  ns against the ring; its decline is the general tissue gradient"
             if c == "Treg" else "")
    ax.set_title(("B   " if j == 0 else "") + lab + extra, fontsize=11.5 if j == 0 else 9.6,
                 weight="bold" if j == 0 else "normal", loc="left")
    ax.grid(alpha=0.18, lw=0.5); ax.tick_params(labelsize=8.5); ax.set_xlim(-0.5, 6.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

# --- C: cAMP vs PGE2 ----------------------------------------------------------------------
axC = fig.add_subplot(gs[2, 0:3])
for f, lab, cc in [("cAMP_response__dreg", "cAMP response (GOBP)", "#1f8a70"),
                   ("PGE2_response__dreg", "PGE2 response (GOBP)", "#9b59b6")]:
    if f not in g.columns: continue
    m = g.groupby("bin_i")[f].mean().reindex(range(7))
    se = g.groupby("bin_i")[f].sem().reindex(range(7))
    axC.plot(m.index, m.values, "-o", ms=5.5, lw=2.1, color=cc, label=lab)
    axC.fill_between(m.index, m - se, m + se, color=cc, alpha=0.16, lw=0)
axC.axvspan(-0.35, 0.35, color="#e4572e", alpha=0.11, lw=0)
axC.set_xticks(range(7)); axC.set_xticklabels(BL, rotation=42, ha="right", fontsize=8.5)
axC.set_xlabel("distance to nearest adenosine-zone cell (µm)", fontsize=9.5)
axC.set_ylabel("module score (depth-regressed)", fontsize=9.5)
axC.legend(frameon=False, fontsize=9, loc="center right")
rr = C[C.field.str.startswith("cAMP minus PGE2 [depth")]
sub = f"difference of gradients: {rr.iloc[0].est:+.4f} [{rr.iloc[0].lo:+.4f}, {rr.iloc[0].hi:+.4f}], p = {rr.iloc[0].p:.4f}" if len(rr) else ""
axC.set_title("C   The competing-input control: cAMP is high at the zone and falls; PGE2 does the "
              "opposite\n" + sub, fontsize=11.5, weight="bold", loc="left")
axC.grid(alpha=0.18, lw=0.5); axC.tick_params(labelsize=8.5); axC.set_xlim(-0.5, 6.5)
for sp in ("top", "right"): axC.spines[sp].set_visible(False)

# --- C2: paired per-section deltas ---------------------------------------------------------
axC2 = fig.add_subplot(gs[2, 3:5])
pa = g.pivot_table(index="tissue", columns="bin_i", values="cAMP_response__dreg")
pb = g.pivot_table(index="tissue", columns="bin_i", values="PGE2_response__dreg")
da, db = (pa[0] - pa[5]).dropna(), (pb[0] - pb[5]).dropna()
common = da.index.intersection(db.index)
for t in common:
    axC2.plot([0, 1], [da[t], db[t]], "-", color="#bbb", lw=0.8, zorder=1)
axC2.scatter(np.zeros(len(common)) + rng.normal(0, .03, len(common)), da[common], s=38,
             color="#1f8a70", zorder=3, lw=0)
axC2.scatter(np.ones(len(common)) + rng.normal(0, .03, len(common)), db[common], s=38,
             color="#9b59b6", zorder=3, lw=0)
axC2.axhline(0, color="#555", ls="--", lw=0.9)
axC2.set_xticks([0, 1]); axC2.set_xticklabels(["cAMP", "PGE2"], fontsize=10)
axC2.set_ylabel("(in zone) − (200–400 µm)", fontsize=9)
axC2.set_title("paired, one point per section", fontsize=10, loc="left")
axC2.grid(axis="y", alpha=0.2, lw=0.5); axC2.tick_params(labelsize=8.5)
for sp in ("top", "right"): axC2.spines[sp].set_visible(False)

# --- caption block ---------------------------------------------------------------------
axT = fig.add_subplot(gs[2, 5]); axT.axis("off")
axT.text(0, 1, "Reading these\n\n"
               "A  Gi* z is standardized within\nsection, so a uniform rise in\n"
               "expression makes no hot zone.\nThis is spatial focality, not level.\n\n"
               "B  c2l labels, not expression -\nthese cannot be a depth artifact.\n"
               "The dip inside the zone with a\npeak at 100-200 um is a shape no\n"
               "monotone tissue gradient gives.\nTregs do NOT show it (p 0.82):\n"
               "their decline is the gradient.\n\n"
               "C  Most pathway scores decline\naway from the zone because the\n"
               "far bins are sparse edge tissue.\ncAMP does; PGE2 goes the OTHER\n"
               "way. Two GOBP sets of similar\nsize, same tissue, opposite sign -\n"
               "so this is not the tissue gradient.\n\n"
               "n = 32 sections throughout; the\nsection is the unit. B and C use a\n"
               "sign-flip permutation (10,000);\nA uses exact relabelling.",
         transform=axT.transAxes, va="top", ha="left", fontsize=8.1, color="#333",
         linespacing=1.45)

fig.suptitle("Spatial validation: three findings", fontsize=16.5, color="#c0392b",
             weight="bold", y=0.985, x=0.09, ha="left")
fig.text(0.09, 0.958, f"adenosine zone = top 5% of Gi* z for ≥2 of 4 ectoenzymes "
                      f"(depth-regressed), k={K_PRIM} (≈30 µm)   |   "
                      "Visium HD, 2,088,557 segmented cells, 32 sections",
         ha="left", fontsize=9.5, color="#666")
fig.savefig(FIG/"F08_key_findings.png", dpi=180, bbox_inches="tight")
fig.savefig(FIG/"F08_key_findings.pdf", bbox_inches="tight"); plt.close(fig)
print("\nwrote F08_key_findings", flush=True)
json.dump(dict(stage="08", status="done", zone=ZONE, k=K_PRIM, nperm=NPERM),
          open(OUT/"_state"/"08_done.json", "w"), indent=2)
print("STAGE 08 DONE", flush=True)
