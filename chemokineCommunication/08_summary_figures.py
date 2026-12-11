# %% [markdown]
# # 08 - Summary figures
#
# Five charts, one per question. Hue = CAR (PSCA orange, TAG72 blue, untreated grey), solid line or filled
# marker = with RT. Points are animals or sections, never cells.
#
# | figure | question |
# |---|---|
# | `S1_hotzone_chemokines` | Which chemokines and receptors do the hot zones carry, and how does the CAR change it? |
# | `S2_receivers_around_zones` | Do receiver cells gather around hot zones, and around *their own* ligand? |
# | `S3_predicted_pull` | Does the modeled attraction point at the hot zones, and how much of it do they make? |
# | `S4_muspan_proximity` | MuSpAn cross-PCF per chemokine family |
# | `S5_rt_in_psca` | What separates RT + PSCA from PSCA? |

# %%
import warnings; warnings.filterwarnings("ignore")
import itertools, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

PROJ = Path("/Users/janzules/Roselab/Spatial/CAR_T"); OUT = PROJ/"results/chemokine_communication"; FIG = PROJ/"figures/chemokine_communication/summary"; FIG.mkdir(parents=True, exist_ok=True)
CEN, REC, FLD, MUS, RT = [OUT/x for x in ("census", "receptors", "fields", "muspan", "rt_effect")]; AXES = json.load(open(REC/"axes.json")); rd = lambda f: pd.read_csv(f, dtype={"tumor_loc": str})
INK, MUT, GRID = "#1a1a1a", "#666666", "#e6e6e6"; CCOL = {"NoTx": "#bdbdbd", "CyT72": "#2a78d6", "RTCyT72": "#2a78d6", "CyPSCA": "#eb6834", "RTCyPSCA": "#eb6834"}
PRETTY = {"NoTx": "untreated", "CyT72": "TAG72", "RTCyT72": "RT+TAG72", "CyPSCA": "PSCA", "RTCyPSCA": "RT+PSCA"}; ORDER = list(PRETTY); DIV = LinearSegmentedColormap.from_list("d", ["#1757ac", "#84b9f3", "#efefef", "#f2a08a", "#b3261e"])
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9a9a", "axes.linewidth": .7, "xtick.color": MUT, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.facecolor": "white", "savefig.facecolor": "white"})
isrt = lambda c: c.startswith("RT"); mk = lambda c: dict(mfc=CCOL[c] if isrt(c) or c == "NoTx" else "white", mec=CCOL[c], mew=1.4)
def save(fig, n): fig.savefig(FIG/f"{n}.png", dpi=220, bbox_inches="tight", pad_inches=.08); fig.savefig(FIG/f"{n}.pdf", bbox_inches="tight", pad_inches=.08); plt.close(fig); print("wrote", n)
def ptxt(p): return "p < 0.001" if p < .001 else f"p = {p:.3f}" if p < .1 else f"p = {p:.2f}"

# %% [markdown]
# ## S1 - what the hot zones carry

# %%
S = pd.read_csv(CEN/"census_summary.csv"); R = rd(CEN/"census_by_section.csv"); s = S[S.measurable & S.cls.isin(["ligand", "receptor"])].sort_values(["cls", "log2_enrich"], ascending=[False, True]); genes = s.gene.tolist()
R["mouse"] = R.condition + R.animal.str.rsplit("_", n=1).str[1]; mm = R.groupby(["gene", "mouse"]).log2_enrich.mean(); ref = (s.log2_enrich - s.log2_beyond_myeloid).mean(); y = np.arange(len(genes)) + np.where(s.cls == "ligand", 1.2, 0)
fig, ax = plt.subplots(1, 2, figsize=(11.2, 9.2), gridspec_kw=dict(width_ratios=[1, 1.02], wspace=.06)); a = ax[0]
for yi, g, b, q in zip(y, genes, s.log2_beyond_myeloid, s.q_beyond):
    c = "#eb6834" if b > 0 and q < .05 else "#2a78d6" if b < 0 and q < .05 else "#8a8a8a"; v = mm[g].to_numpy(); a.plot(np.percentile(v, [10, 90]), [yi, yi], color=c, lw=2, alpha=.45, solid_capstyle="round"); a.plot(v.mean(), yi, "o", color=c, ms=7, mec="white", mew=1)
a.axvline(0, color="#9a9a9a", lw=.8); a.axvline(ref, color=INK, lw=1, ls=(0, (4, 3))); a.text(ref + .05, y.max() + 1.0, "what extra myeloid\ncells alone would give", fontsize=8, color=MUT, va="bottom"); a.set(yticks=y, ylim=(-.8, y.max() + .8), xlim=(-1.6, 3.6), xlabel="log2 (inside hot zone / rest of the section)"); a.set_yticklabels([g.upper() for g in genes], fontsize=8.5); a.tick_params(axis="y", length=0); a.grid(axis="x", color=GRID, lw=.7); a.set_axisbelow(True)
a.text(0, 1.085, "Enrichment in IFN-γ hot zones", transform=a.transAxes, fontsize=10.5, weight="bold"); a.text(-1.55, y[s.cls == "receptor"].max() + .75, "receptors", fontsize=8.5, color=MUT, style="italic"); a.text(-1.55, y.max() + .75, "ligands", fontsize=8.5, color=MUT, style="italic")
a.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in [("#eb6834", "above the myeloid level (q < 0.05)"), ("#8a8a8a", "tracks it"), ("#2a78d6", "below it (q < 0.05)")]], loc="lower right", frameon=False, fontsize=8, handletextpad=.2)
cols = [(l, c) for c in ORDER for l in "12"]; W = R.groupby(["gene", "tumor_loc", "condition", "animal"]).rate_in.mean().groupby(["gene", "tumor_loc", "condition"]).mean().unstack([1, 2]); W = W.reindex(genes)[cols]; T = [c for c in cols if c[1] != "NoTx"]; L = np.log2(W + .02); L = L.sub(L[T].mean(axis=1), axis=0); b = ax[1]; xs = np.arange(len(cols)) + np.repeat([0, .35, .35, .7, .7], 2)
for j, c in enumerate(cols):
    for yi, v in zip(y, L[c]): b.add_patch(plt.Rectangle((xs[j] - .48, yi - .46), .96, .92, fc=DIV(TwoSlopeNorm(0, -3, 3)(v)), ec="none"))
mx = W.max(axis=1)
for yi, v in zip(y, mx): b.text(xs[-1] + .75, yi, f"{v:.1f}" if v >= 1 else f"{v:.2f}", va="center", fontsize=7.8, color=MUT)
b.text(xs[-1] + .75, y.max() + .85, "peak\nUMIs\n/10k", fontsize=7.5, color=MUT, va="bottom"); b.set(xlim=(-.7, xs[-1] + 1.8), ylim=(-.8, y.max() + .8), yticks=[]); b.set_xticks(xs); b.set_xticklabels(["Tu1", "Tu2"] * 5, fontsize=8); b.tick_params(length=0)
for k, c in enumerate(ORDER): b.text(xs[2*k:2*k+2].mean(), -1.95, PRETTY[c], ha="center", va="top", fontsize=8.8, weight="bold", color=INK if c != "NoTx" else MUT)
for sp_ in ("left", "bottom"): b.spines[sp_].set_visible(False)
b.text(0, 1.085, "Amount inside the hot zones, by condition", transform=b.transAxes, fontsize=10.5, weight="bold"); cax = b.inset_axes([.28, 1.022, .42, .011]); cb = fig.colorbar(mpl.cm.ScalarMappable(TwoSlopeNorm(0, -3, 3), DIV), cax=cax, orientation="horizontal"); cb.ax.xaxis.set_ticks_position("top"); cb.ax.tick_params(labelsize=7.5, length=2); cb.set_ticks([-3, 0, 3]); cb.set_ticklabels(["1/8x", "treated mean", "8x"]); cb.outline.set_visible(False)
fig.text(.5, .035, "Left: mean of 17 mice, bar = 10th–90th percentile. Right: row-scaled; mean over animals. Tu1 is the irradiated tumor in the RT arms.", ha="center", fontsize=8, color=MUT); save(fig, "S1_hotzone_chemokines")

# %% [markdown]
# ## S2 - receivers around the zones, and around their own ligand

# %%
Pf = rd(REC/"receiver_distance_profile.csv"); LAB = ["in zone", "0-25", "25-50", "50-100", "100-150", "150-200", "200-300", "300-400"]; x = np.arange(len(LAB)); fig, ax = plt.subplots(1, 2, figsize=(13.4, 4.9), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=.30)); a = ax[0]
m = Pf[Pf.condition != "NoTx"].groupby(["population", "bin", "animal", "tumor_loc"]).ratio.mean().groupby(["population", "bin"]).agg(["median", lambda v: v.quantile(.25), lambda v: v.quantile(.75)]); m.columns = ["m", "lo", "hi"]
for pn, c, ls, lab, dy in [("NK cells", "#f47230", "-", "NK cells", .08), ("Ccr5+ cells", "#00b894", "-", "CCR5+ cells", -.02), ("T cells", "#257de0", "-", "T cells", -.10), ("Cxcr4+ cells", "#9a9a9a", (0, (4, 2)), "CXCR4+ cells", .05), ("tumor cells (Krt8/18)", "#2b2b2b", "-", "tumor cells", -.02)]:
    v = m.loc[pn].reindex(LAB); a.fill_between(x, v.lo, v.hi, color=c, alpha=.12, lw=0); a.plot(x, v.m, color=c, lw=2, ls=ls, marker="o", ms=4.5, mec="white", mew=.8); a.text(-.16, v.m.iloc[0] + dy, lab, ha="right", va="center", fontsize=8.8, color=INK)
a.axhline(1, color="#9a9a9a", lw=.8); a.set(xlim=(-2.05, len(LAB) - .7), ylim=(.35, 2.15), ylabel="receivers / depth-matched cells", xlabel="distance from the nearest hot zone (µm)"); a.set_xticks(x); a.set_xticklabels([l.replace("-", "–") for l in LAB], fontsize=7.3); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True); a.set_title("Cells around IFN-γ hot zones, treated tumors"); a.text(len(LAB) - .75, 1.28, "band = middle half of tumors", ha="right", va="bottom", fontsize=7.8, color=MUT)
X = rd(FLD/"specificity_matrix.csv"); X = X[(X.scope == "all") & (X.condition != "NoTx")]; X["mouse"] = X.condition + X.animal.str.rsplit("_", n=1).str[1]; w = X.pivot_table(index=["mouse", "tissue", "receiver"], columns="axis", values="p_higher")[list(AXES)]; w = w.sub(w.mean(axis=1), axis=0); w = w - w.groupby(level=[0, 1]).transform("mean"); mw = w.groupby(["mouse", "receiver"]).mean()
rows = ["T cells", "NK cells", "Ccr5+ cells", "Ccr2+ cells", "Ccr1+ cells", "Cxcr4+ cells", "Ccr7+ cells", "neutrophils"]; col = ["CXCR3", "CXCR6", "CCR5", "CCR2", "CCR1", "CXCR4", "CCR7", "CXCR2"]; MATCH = {("T cells", "CXCR3"), ("T cells", "CXCR6"), ("NK cells", "CCR5"), ("NK cells", "CCR2"), ("Ccr5+ cells", "CCR5"), ("Ccr2+ cells", "CCR2"), ("Ccr1+ cells", "CCR1"), ("Cxcr4+ cells", "CXCR4"), ("Ccr7+ cells", "CCR7"), ("neutrophils", "CXCR2")}; b = ax[1]; n = TwoSlopeNorm(0, -3, 3)
def flip(v): v = v.dropna().to_numpy(); Q = np.array(list(itertools.product([1, -1], repeat=len(v))), np.int8); return float((np.abs(Q @ v) >= abs(v.sum()) - 1e-9).mean())
for i, r in enumerate(rows):
    for j, c in enumerate(col):
        v = mw[c].xs(r, level="receiver"); e = 100 * v.mean(); b.add_patch(plt.Rectangle((j - .47, i - .47), .94, .94, fc=DIV(n(e)), ec="none"))
        if (r, c) in MATCH: p = flip(v); b.add_patch(plt.Rectangle((j - .47, i - .47), .94, .94, fc="none", ec=INK, lw=1.8)); b.text(j, i, f"{e:+.1f}" + ("*" if p < .005 else ""), ha="center", va="center", fontsize=8.8, weight="bold" if p < .005 else "normal", color="white" if abs(e) > 2.2 else INK)
b.set(xlim=(-.6, 7.6), ylim=(7.6, -.6)); b.set_xticks(range(8)); b.set_xticklabels(["CXCL9/10", "CXCL16", "CCL3/4/5", "CCL2/7/12", "CCL3/5/6/7/9", "CXCL12", "CCL19/21", "CXCL1/2/3/5/7"], rotation=38, ha="right", fontsize=8); b.set_yticks(range(8)); b.set_yticklabels([r.replace("Ccr", "CCR").replace("Cxcr", "CXCR") for r in rows]); b.tick_params(length=0)
for sp_ in ("left", "bottom"): b.spines[sp_].set_visible(False)
b.set_title("Do cells sit closer to their own ligand than to others?"); b.text(-.5, 9.75, "Extra chance (points) of sitting higher in that ligand's field than a matched cell within 100 µm,\nafter removing what the cell type does with every ligand and the ligand with every cell type.\nOutlined = the receptor's own ligand; * p < 0.005, exact sign flip over 13 mice.", fontsize=7.8, color=MUT, va="top"); save(fig, "S2_receivers_around_zones")

# %% [markdown]
# ## S3 - the predicted pull

# %%
M = rd(FLD/"section_metrics.csv"); M = M[(M.L == 100) & (M.kd_mult == 1) & (M.condition != "NoTx")]; fam = M.groupby("axis").cos_to_zone.median().sort_values().index.tolist(); fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4), gridspec_kw=dict(wspace=.10), sharey=True); rng = np.random.default_rng(0); LN = {k: "/".join(g.upper() for g in v["ligands"][:3]) + ("…" if len(v["ligands"]) > 3 else "") for k, v in AXES.items()}
for a, v, nl, sc, t, xl in [(ax[0], "cos_to_zone", "null_cos", 1, "Pull on nearby receivers points at the hot zone", "alignment (1 = straight at it, 0 = no direction)"), (ax[1], "emission_share", "null_emission_share", 100, "Share of the ligand made inside hot zones", "% of the section's ligand")]:
    for i, f in enumerate(fam):
        q = M[M.axis == f].groupby(["condition", "tumor_loc", "animal"])[[v, nl]].mean().reset_index(); j = rng.uniform(-.2, .2, len(q))
        for c in ORDER[1:]: k = q.condition == c; a.plot(sc * q[v][k], i + j[k], "o", ms=5, alpha=.9, **mk(c))
        a.plot([sc * q[nl].median()] * 2, [i - .36, i + .36], color=INK, lw=1.6, ls=(0, (2, 1.5))); a.plot(sc * q[v].median(), i, "|", color=INK, ms=22, mew=2.2)
    a.grid(axis="x", color=GRID, lw=.7); a.set_axisbelow(True); a.set_title(t); a.set_xlabel(xl); a.tick_params(axis="y", length=0)
ax[0].set_yticks(range(len(fam))); ax[0].set_yticklabels([f"{f}\n{LN[f]}" for f in fam], fontsize=8.2); ax[0].set_ylim(-.6, len(fam) - .4)
ax[1].legend(handles=[Line2D([], [], marker="o", ls="", label=PRETTY[c], ms=6, **mk(c)) for c in ORDER[1:]] + [Line2D([], [], color=INK, lw=2.2, label="median"), Line2D([], [], color=INK, lw=1.6, ls=(0, (2, 1.5)), label="random zones")], frameon=False, fontsize=8, loc="lower right"); fig.text(.5, -.06, "Points are tumors. Hot zones hold 5% of cells. Receivers 15–300 µm outside a hot zone; steady-state diffusion model, decay length 100 µm.", ha="center", fontsize=8, color=MUT); save(fig, "S3_predicted_pull")

# %% [markdown]
# ## S4 - MuSpAn cross-PCF

# %%
Q = rd(MUS/"cross_pcf.csv"); Q = Q[Q.condition != "NoTx"]; g = Q.groupby(["axis", "condition", "tumor_loc", "animal", "r_um"]).ratio.mean().groupby(["axis", "condition", "r_um"]).median(); fig, ax = plt.subplots(2, 4, figsize=(12.4, 5.6), sharex=True, gridspec_kw=dict(wspace=.26, hspace=.42))
for a, f in zip(ax.ravel(), AXES):
    for c in ORDER[1:]:
        if (f, c) in g.index.droplevel(2): v = g[f, c]; v = v[v.index < 200]; a.plot(v.index, v, color=CCOL[c], lw=2, ls="-" if isrt(c) else (0, (3.5, 1.8)))
    a.axhline(1, color="#9a9a9a", lw=.8); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True); a.set_title(f"{f}: {LN[f]}", fontsize=9); a.text(.98, .95, f"→ {AXES[f]['receivers'].replace('Ccr', 'CCR').replace('Cxcr', 'CXCR')}", transform=a.transAxes, ha="right", va="top", fontsize=8, color=MUT); top = max(1.35, float(np.nanmax(g[f].values)) * 1.08); a.set_ylim(min(.85, float(np.nanmin(g[f].values)) * .95), top)
for a in ax[1]: a.set_xlabel("distance from a ligand source (µm)")
for a in ax[:, 0]: a.set_ylabel("receivers / matched cells")
fig.legend(handles=[Line2D([], [], color=CCOL[c], lw=2, ls="-" if isrt(c) else (0, (3.5, 1.8)), label=PRETTY[c]) for c in ORDER[1:]], ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.02)); fig.text(.5, -.02, "MuSpAn cross-PCF, one domain per family per section, tissue outline as the boundary. 1 = no closer than cells of equal sequencing depth. Median of animals; y-axes differ.", ha="center", fontsize=8, color=MUT); save(fig, "S4_muspan_proximity")

# %% [markdown]
# ## S5 - what separates RT + PSCA from PSCA

# %%
K = rd(RT/"compartments_by_section.csv"); D5 = rd(RT/"tumor_strata_by_section.csv"); T = pd.read_csv(RT/"tumor_compartment_tests.csv").set_index(["genes", "readout"]); G5 = pd.read_csv(RT/"nest_genes_matched_on_keratin.csv"); fig, ax = plt.subplots(1, 4, figsize=(15.2, 5.0), gridspec_kw=dict(width_ratios=[.62, 1.45, .95, 1.1], wspace=.36)); PAIRS = [("CyT72", "RTCyT72"), ("CyPSCA", "RTCyPSCA")]
def pair(a, d, col, x0, car):
    """no RT -> RT for one CAR: animals as points (circle = Tu1, square = Tu2), means joined."""
    q = d.groupby(["condition", "tumor_loc", "animal"])[col].mean()
    for s_, m_ in (("1", "o"), ("2", "s")):
        v = [q[c, s_] for c in car]; a.plot([x0 - .2, x0 + .2], [u.mean() for u in v], color=CCOL[car[0]], lw=2, alpha=.85, zorder=2)
        for xx, u, c in zip((x0 - .2, x0 + .2), v, car): a.plot(np.full(len(u), xx), u, m_, ms=5.5, zorder=3, **mk(c))
def pline(a, x0, p, car): a.text(x0, 1.015 if car == "PSCA" else 1.06, f"{car}: {ptxt(p)}", transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.8, color=INK if car == "PSCA" else MUT)
one = K[K.genes == "NK / cytotoxic genes"].assign(pct=lambda d: 100 * d.share_tumor_rich); a = ax[0]
for i, c in enumerate(PAIRS): pair(a, one, "pct", i, c)
for car in ("PSCA", "TAG72"): pline(a, .5, T.loc[("(tissue)", "share_tumor_rich"), f"{car}_p"], car)
a.set_xticks([0, 1]); a.set_xticklabels(["TAG72", "PSCA"]); a.set_xlim(-.55, 1.55); a.set_ylabel("% of RNA outside hot zones"); a.set_title("Tumor-rich tissue", pad=32); a = ax[1]
for i, (col, test) in enumerate([("hot_zone", "hot_zone"), ("poor_vs_zone", "poor_vs_zone"), ("rich_vs_zone", "rich_vs_zone")]):
    d_ = one if col != "hot_zone" else one.assign(hot_zone=one.hot_zone - one.groupby("condition").hot_zone.transform("mean").mean())
    for k, c in enumerate(PAIRS): pair(a, d_, col, 2.5 * i + k, c)
    for car in ("PSCA", "TAG72"): pline(a, 2.5 * i + .5, T.loc[("NK / cytotoxic genes", test), f"{car}_p"], car)
a.axhline(0, color="#9a9a9a", lw=.8); a.set_xticks([2.5 * i + .5 for i in range(3)]); a.set_xticklabels(["inside\nhot zones", "tumor-poor tissue\nvs hot zones", "tumor-rich tissue\nvs hot zones"]); a.tick_params(axis="x", length=0); a.set_ylabel("NK / cytotoxic signal (log2)"); a.set_title("NK / cytotoxic signal by compartment", pad=32); a = ax[2]
d = D5[(D5.genes == "NK / cytotoxic genes") & (D5.kind == "depth")].groupby(["condition", "tumor_loc", "animal", "stratum"]).v.mean().groupby(["condition", "stratum"])
for j, c in enumerate(("CyT72", "RTCyT72", "CyPSCA", "RTCyPSCA")): v, k, se = d.mean()[c], d.size()[c], d.sem()[c]; v, se = v[k >= 2], se[k >= 2]; dx = (j - 1.5) * .05; a.errorbar(v.index + dx, v, yerr=se, color=CCOL[c], lw=2, elinewidth=1, ls="-" if isrt(c) else (0, (3.5, 1.8)), marker="o", ms=5.5, zorder=3 if "PSCA" in c else 2, **mk(c))
a.axhline(0, color="#9a9a9a", lw=.8); a.text(3.2, .07, "level in own hot zones", ha="right", fontsize=7.6, color=MUT); a.set(xticks=range(4), ylim=(-4.4, .5)); a.set_xticklabels(["0–25", "25–60", "60–150", ">150"]); a.set_xlabel("depth into the tumor nest (µm)"); a.set_ylabel("log2 vs own hot zones"); a.set_title("NK / cytotoxic, by depth", pad=32)
for car in ("PSCA", "TAG72"): pline(a, 1.5, T.loc[("NK / cytotoxic genes", "fall-off per 100 um into the nest"), f"{car}_p"], car)
a = ax[3]; show = [("NK / cytotoxic", ["Ncr1", "Gzmb", "Prf1", "Nkg7", "Gzma", "Klrk1"]), ("T cell", ["Cd3d", "Cd3e", "Trac", "Cd8a", "Cd8b1"]), ("chemokine", ["Cxcl9", "Cxcl10", "Ccl5", "Ccl4"])]; yy, lab, pos_ = 0, [], []
for grp_, gl in show:
    a.text(-1.52, yy - .85, grp_, fontsize=8.2, style="italic", color=MUT, va="center")
    for g_ in gl:
        r = G5[G5.gene == g_].iloc[0]; a.plot([r.TAG72_d, r.PSCA_d], [yy, yy], color="#d9d9d9", lw=1.5, zorder=1); a.plot(r.TAG72_d, yy, "o", ms=6.5, color=CCOL["CyT72"], mec="white", zorder=2); a.plot(r.PSCA_d, yy, "o", ms=7.5, color=CCOL["CyPSCA"], mec="white", zorder=3)
        if r.PSCA_q < .1: a.text(r.PSCA_d - .07, yy, "**" if r.PSCA_q < .05 else "*", ha="right", va="center", fontsize=11, color=INK)
        lab.append(g_); pos_.append(yy); yy += 1
    yy += 1.3
a.axvline(0, color="#9a9a9a", lw=.8); a.set(yticks=pos_, ylim=(yy - 1.2, -1.5), xlim=(-1.55, 1.1), xlabel="RT effect in tumor-rich tissue (log2)"); a.set_yticklabels(lab, fontsize=8.4); a.tick_params(axis="y", length=0); a.set_title("RT effect in the nests, by gene", pad=32); a.text(.5, 1.015, "matched on keratin, vs own hot zones; ** q < 0.05, * q < 0.1", transform=a.transAxes, ha="center", va="bottom", fontsize=7.8, color=MUT)
for a in ax[:3]: a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True)
ax[3].grid(axis="x", color=GRID, lw=.7); ax[3].set_axisbelow(True)
fig.legend(handles=[Line2D([], [], color=CCOL[c], lw=2, ls="-" if isrt(c) else (0, (3.5, 1.8)), marker="o", ms=6, label=PRETTY[c], **mk(c)) for c in ORDER[1:]] + [Line2D([], [], marker="o", ls="", color=MUT, label="Tu1 (irradiated in RT arms)"), Line2D([], [], marker="s", ls="", color=MUT, label="Tu2")], ncol=6, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.10)); save(fig, "S5_rt_in_psca"); print("STAGE 08 DONE")

# %%
try:                                   # in Jupyter, show what was written
    get_ipython()
    from IPython.display import Image as _Img, display
    for f in sorted(FIG.glob("S*.png")): display(_Img(str(f), width=1000))
except NameError: pass
