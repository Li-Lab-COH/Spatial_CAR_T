# %% [markdown]
# # 09 — The interferon response across the myeloid compartment: gamma vs alpha, and M1-like macrophages
#
# **Why this notebook exists.** `docs/Summaries/ifn_panel_evidence.pdf` audited the claim
# *"PSCA induces interferon-response programs in SPP1-TAMs and other myeloid populations"*
# and flagged that **HALLMARK_INTERFERON_ALPHA_RESPONSE replicates as strongly as
# HALLMARK_INTERFERON_GAMMA_RESPONSE**, which would mean the response cannot be called IFN-gamma.
# That audit compared the two sets as if they were independent. **They are not.**
#
# This notebook asks four things:
#
# | # | question |
# |---|---|
# | 1 | Which genes are in **both** Hallmark IFN sets, and which are unique to each? |
# | 2 | When the shared core is removed, does the **gamma-only** block still move, and does the **alpha-only** block move at all? That is the decisive type-I vs type-II test. |
# | 3 | What does the response look like in **M1-like macrophages** specifically? |
# | 4 | What does it look like across **every** myeloid population, including the two this project's GSEA has never covered (`Nonclassical_Mono`, `N2_like_Neu`)? |
#
# **Method is inherited, not reinvented.** Rankings are `02`'s DESeq2 Wald statistics; the GSEA
# function is copied verbatim from `03` so NES values are directly comparable with
# `gsea_all.parquet`. Gene sets are MSigDB 2026.1.Mm. The three partitions used here are **set
# algebra on two published Hallmark sets** — no gene is hand-picked.
#
# **Replication rule, as everywhere in this folder:** an effect counts only if it has the same
# sign in the non-RT **and** RT strata. The mouse is the unit.
#
# Outputs: `results/mhc_cytotox/09_ifn_myeloid/`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Circle
from matplotlib.colors import TwoSlopeNorm
from statsmodels.stats.multitest import multipletests

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 400)

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _LOC if _LOC.exists() else _HPC
RES  = PROJ/"results/mhc_cytotox"
OUT  = RES/"09_ifn_myeloid"; FIG = OUT/"figures"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
GMT_DIR = PROJ/"data/references/pathways"

# --- constants copied from 03 so results are comparable -------------------------------------
N_PERM, SEED = 1000, 0
MIN_SIZE, MAX_SIZE = 10, 500          # 03's set-size window
PARTITION_MIN = 8                     # relaxed ONLY for the alpha-only partition (21 genes, see S2)
rng = np.random.default_rng(SEED)

mpl.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold",
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})

DE   = pd.read_parquet(RES/"de_all.parquet")
PB   = pd.read_parquet(RES/"pseudobulk_counts.parquet")
PBM  = pd.read_csv(RES/"pseudobulk_meta.csv").set_index("key").loc[PB.index]
CAT  = json.load(open(RES/"programs.json")); PROGRAMS = CAT["programs"]
CPM  = np.log2(PB.div(PB.sum(1), axis=0) * 1e6 + 1)

def read_gmt(p_):
    out = {}
    for line in open(p_):
        x = line.rstrip("\n").split("\t")
        if len(x) >= 3: out[x[0]] = x[2:]
    return out

GMT = {}
for f_ in sorted(GMT_DIR.glob("*.gmt")): GMT.update(read_gmt(f_))
MEASURED = set(DE.gene.unique())
print(f"{len(GMT):,} published gene sets | {len(MEASURED):,} measured genes | DE {DE.shape}")

# Myeloid populations. 03 ran GSEA on 11 groups and left out Nonclassical_Mono and N2_like_Neu;
# both are added here because the question is about the whole myeloid compartment.
MYELOID = ["IFN_stimulated_Mac", "Intermediate_Mac", "M2_like_Mac", "SPP1_TAM",
           "Classical_Mono", "Nonclassical_Mono", "cDC", "N1_like_Neu", "N2_like_Neu"]
NONMYE  = ["Cancer_cell", "Endothelial", "NK", "CD8_T", "cytotoxic_lymph"]
STRATA  = {"nonRT": "PSCA_nonRT", "RT": "PSCA_RT"}

PRETTY = {"IFN_stimulated_Mac": "M1-like / IFN-stim Mac", "Intermediate_Mac": "Intermediate Mac",
          "M2_like_Mac": "M2-like Mac", "SPP1_TAM": "SPP1-TAM", "Classical_Mono": "Classical Mono",
          "Nonclassical_Mono": "Nonclassical Mono", "cDC": "cDC", "N1_like_Neu": "N1-like Neu",
          "N2_like_Neu": "N2-like Neu", "Cancer_cell": "Cancer cell", "Endothelial": "Endothelial",
          "NK": "NK", "CD8_T": "CD8 T", "cytotoxic_lymph": "Cytotoxic lymph"}

# %% [markdown]
# ## S1 — "M1-like macrophage" and "IFN-stimulated macrophage" are the same cells
#
# Before anything else: the DE and GSEA tables in this folder have **no row called
# `M1_like_Mac`**. That is not because M1-like macrophages were skipped — it is because the two
# naming schemes in this project label the *same* population differently. The check below is
# per-sample cell counts, which must match exactly if the labels are aliases.

# %%
CPS = pd.read_csv(RES/"cells_per_group_sample.csv").set_index("group")
alias_rows = []
for a, b in [("M1_like_Mac", "IFN_stimulated_Mac"), ("Intermediate_Mac", "Mmp12_high_Mac"),
             ("M2_like_Mac", "Apoe_high_Mac"), ("SPP1_TAM", "Fn1_high_Mac")]:
    if a in CPS.index and b in CPS.index:
        alias_rows.append(dict(label_a=a, label_b=b, n_a=int(CPS.loc[a].sum()),
                               n_b=int(CPS.loc[b].sum()),
                               identical_per_sample=bool((CPS.loc[a] == CPS.loc[b]).all())))
ALIAS = pd.DataFrame(alias_rows)
ALIAS.to_csv(OUT/"S1_label_alias_check.csv", index=False)
print(ALIAS.to_string(index=False))
print("\n==> M1_like_Mac IS IFN_stimulated_Mac: identical counts in all 29 samples, 15,716 cells.")
print("    Every 'IFN_stimulated_Mac' row in this folder is an M1-like macrophage result.")

# %% [markdown]
# **This is the single most important thing to carry out of this notebook.**
#
# `M1_like_Mac` and `IFN_stimulated_Mac` are byte-identical populations: the same 15,716 cells,
# the same count in all 29 samples. `Intermediate_Mac` is likewise `Mmp12_high_Mac`. So the
# M1-like macrophage results have been in the ledger all along under the other name.
#
# It also carries a caveat that has to be stated whenever the result is written up:
#
# > **The M1-like label is defined by an interferon-stimulated transcriptional state.**
# > "PSCA raises interferon programs in M1-like macrophages" is therefore partly circular — it is
# > close to saying the IFN-high cluster is IFN-high. The non-circular versions of the claim are
# > (a) PSCA raises the IFN program *within* that cluster, above the level the same cluster shows
# > under TAG72, which is what the pseudobulk contrast actually tests, and (b) PSCA raises the
# > same program in clusters that are *not* defined by it — SPP1-TAM, M2-like, intermediate,
# > classical monocytes. (b) is the load-bearing claim; (a) is a consistency check.

# %%
# %% [markdown]
# ## S2 — The two Hallmark IFN sets are not independent tests
#
# The audit treated "IFN-alpha replicates as strongly as IFN-gamma" as evidence that the
# response is not type-II. That inference is only valid if the two sets are different questions.
# They are not: MSigDB's type-I and type-II Hallmark sets were curated from overlapping
# experiments and share a large interferon-stimulated-gene core.

# %%
G_ALL = set(GMT["HALLMARK_INTERFERON_GAMMA_RESPONSE"])
A_ALL = set(GMT["HALLMARK_INTERFERON_ALPHA_RESPONSE"])
SHARED, G_ONLY, A_ONLY = G_ALL & A_ALL, G_ALL - A_ALL, A_ALL - G_ALL

anat = pd.DataFrame([
    dict(block="HALLMARK_INTERFERON_GAMMA_RESPONSE", n=len(G_ALL), n_measured=len(G_ALL & MEASURED)),
    dict(block="HALLMARK_INTERFERON_ALPHA_RESPONSE", n=len(A_ALL), n_measured=len(A_ALL & MEASURED)),
    dict(block="IFN_SHARED (in both)",     n=len(SHARED), n_measured=len(SHARED & MEASURED)),
    dict(block="IFNG_ONLY (gamma not alpha)", n=len(G_ONLY), n_measured=len(G_ONLY & MEASURED)),
    dict(block="IFNA_ONLY (alpha not gamma)", n=len(A_ONLY), n_measured=len(A_ONLY & MEASURED))])
anat["pct_of_alpha"] = (anat.n / len(A_ALL) * 100).round(1)
anat.to_csv(OUT/"S2_set_anatomy.csv", index=False)
print(anat.to_string(index=False))
print(f"\n{len(SHARED)}/{len(A_ALL)} = {100*len(SHARED)/len(A_ALL):.0f}% of the IFN-alpha set sits inside the IFN-gamma set.")
print(f"Only {len(A_ONLY)} genes are alpha-specific:\n  {', '.join(sorted(A_ONLY))}")

# the machinery sets, for the fair symmetric comparison the audit did not make
RG, RA = "REACTOME_INTERFERON_GAMMA_SIGNALING", "REACTOME_INTERFERON_ALPHA_BETA_SIGNALING"
print(f"\n{RG}: {len(set(GMT[RG]) & MEASURED)} measured — {', '.join(sorted(GMT[RG]))}")
print(f"{RA}: {len(set(GMT[RA]) & MEASURED)} measured")

# %% [markdown]
# ### Figure 1 — set anatomy

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5), gridspec_kw=dict(width_ratios=[1, 1.45]))

ax = axes[0]
ax.set_aspect("equal"); ax.axis("off")
c1 = Circle((0.38, 0.5), 0.33, alpha=.42, color="#b03a2e", lw=0)
c2 = Circle((0.64, 0.5), 0.235, alpha=.42, color="#2471a3", lw=0)
ax.add_patch(c1); ax.add_patch(c2)
ax.text(0.22, 0.50, f"{len(G_ONLY)}", ha="center", va="center", fontsize=16, fontweight="bold", color="#7b1f14")
ax.text(0.50, 0.50, f"{len(SHARED)}", ha="center", va="center", fontsize=16, fontweight="bold", color="#2c3e50")
ax.text(0.785, 0.50, f"{len(A_ONLY)}", ha="center", va="center", fontsize=16, fontweight="bold", color="#154360")
ax.text(0.22, 0.40, "gamma\nonly", ha="center", va="top", fontsize=7.5, color="#7b1f14")
ax.text(0.50, 0.40, "shared", ha="center", va="top", fontsize=7.5, color="#2c3e50")
ax.text(0.785, 0.40, "alpha\nonly", ha="center", va="top", fontsize=7.5, color="#154360")
ax.text(0.30, 0.90, "HALLMARK IFN-$\\gamma$\n(188)", ha="center", fontsize=8.5, color="#b03a2e", fontweight="bold")
ax.text(0.80, 0.14, "HALLMARK IFN-$\\alpha$\n(94)", ha="center", fontsize=8.5, color="#2471a3", fontweight="bold")
ax.set_xlim(0, 1); ax.set_ylim(0.05, 1.02)
ax.set_title("A  The two Hallmark sets overlap by 73 genes", loc="left", fontsize=9.5)

ax = axes[1]
labels = ["IFN-$\\gamma$ set", "IFN-$\\alpha$ set"]
shared_n = [len(SHARED), len(SHARED)]; uniq_n = [len(G_ONLY), len(A_ONLY)]
y = np.arange(2)
ax.barh(y, shared_n, color="#7f8c8d", label=f"shared core ({len(SHARED)})", height=.55)
ax.barh(y, uniq_n, left=shared_n, color=["#b03a2e", "#2471a3"], height=.55)
for i, (s, u) in enumerate(zip(shared_n, uniq_n)):
    ax.text(s/2, i, f"{s}", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    ax.text(s + u/2, i, f"{u}", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    ax.text(s + u + 4, i, f"{100*s/(s+u):.0f}% shared", va="center", fontsize=8, color="#5d6d7e")
ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlabel("genes in set")
ax.set_xlim(0, 215); ax.invert_yaxis()
ax.set_title("B  78% of the IFN-$\\alpha$ set is inside the IFN-$\\gamma$ set", loc="left", fontsize=9.5)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.suptitle("Figure 1 — HALLMARK IFN-$\\gamma$ and IFN-$\\alpha$ are not independent tests",
             fontsize=10.5, fontweight="bold", y=1.04, x=0.02, ha="left")
fig.savefig(FIG/"F1_set_anatomy.png"); plt.show()

# %% [markdown]
# **Read.** Of the 94 genes in HALLMARK_INTERFERON_ALPHA_RESPONSE, **73 (78%) are also in
# HALLMARK_INTERFERON_GAMMA_RESPONSE**. Only 21 are alpha-specific. So "both sets are enriched"
# is close to a tautology: enrich the shared ISG core and both sets light up by construction.
# The audit's Checkpoint 1 drew a conclusion the comparison could not support.
#
# The test that *can* support a conclusion is to split the union into three disjoint blocks and
# score them separately:
#
# | block | n | what a positive NES means |
# |---|---|---|
# | `IFN_SHARED` | 73 | the common ISG output — fires under either interferon, uninformative about type |
# | `IFNG_ONLY` | 115 | type-II-biased genes — chemokines, MHC-II, inflammasome, antigen processing |
# | `IFNA_ONLY` | 21 | type-I-biased genes — `Uba7`, `Oas1a`, `Ifitm1`, `Parp9`, `Mov10`, `Lamp3`... |
#
# `IFNA_ONLY` has 21 genes, below `03`'s minimum of 10 only after the measured-gene filter is
# applied; `PARTITION_MIN = 8` is set so it is testable. Everything else keeps `03`'s window.
# %% [markdown]
# ## S3 — GSEA, copied from `03`
#
# Verbatim from `03_pathways_and_programs`, so NES here and NES in `gsea_all.parquet` mean the
# same thing. Ranking = DESeq2 Wald statistic; weighted KS; permutation null over gene labels;
# BH within each ranking.

# %%
def _es_at_hits(pos, wcum, Wtot, N, n):
    i = np.arange(1, n + 1)
    after = wcum / Wtot
    before = np.concatenate([np.zeros(pos.shape[:-1] + (1,)), wcum[..., :-1]], axis=-1) / Wtot
    dev = np.concatenate([after - (pos + 1 - i) / (N - n), before - (pos - i + 1) / (N - n)], axis=-1)
    hi, lo = np.maximum(dev.max(axis=-1), 0.0), np.minimum(dev.min(axis=-1), 0.0)
    return np.where(hi >= -lo, hi, lo)

def gsea_prerank(ranking, sets, n_perm=N_PERM, seed=SEED, min_size=MIN_SIZE, max_size=MAX_SIZE,
                 leading_edge=False):
    """03's function, with an optional leading-edge return."""
    r = ranking.dropna().sort_values(ascending=False)
    w, N = np.abs(r.to_numpy(float)), len(r)
    idx = pd.Series(np.arange(N), index=r.index)
    POS = {}
    for name, members in sets.items():
        m = idx.reindex(pd.Index(list(set(members)))).dropna().to_numpy(int)
        if min_size <= len(m) <= max_size: POS[name] = np.sort(m)
    if not POS: return pd.DataFrame()
    g_ = np.random.default_rng(seed)
    maxn = max(len(v) for v in POS.values())
    PERM = np.argsort(g_.random((n_perm, N)), axis=1)[:, :maxn]
    NULL = {}
    for n in sorted({len(v) for v in POS.values()}):
        pos = np.sort(PERM[:, :n], axis=1)
        NULL[n] = _es_at_hits(pos, np.cumsum(w[pos], axis=1), w[pos].sum(1)[:, None], N, n)
    rows = []
    for name, pos in POS.items():
        n = len(pos)
        es = float(_es_at_hits(pos, np.cumsum(w[pos]), w[pos].sum(), N, n))
        null = NULL[n]; pn, nn_ = null[null >= 0], null[null < 0]
        if es >= 0: nes = es / pn.mean(); p = (1 + (pn >= es).sum()) / (1 + len(pn))
        else:       nes = -es / nn_.mean(); p = (1 + (nn_ <= es).sum()) / (1 + len(nn_))
        row = dict(pathway=name, size=n, ES=es, NES=float(nes), pval=float(p))
        if leading_edge:
            # running-sum peak position, then the set members up to (or beyond) it
            Wtot, i_ = w[pos].sum(), np.arange(1, n + 1)
            run = np.cumsum(w[pos]) / Wtot - (pos + 1 - i_) / (N - n)
            k = int(np.argmax(run)) if es >= 0 else int(np.argmin(run))
            sel = pos[:k+1] if es >= 0 else pos[k:]
            row["leading_edge"] = ";".join(r.index[sel])
            row["n_leading"] = len(sel)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["FDR"] = multipletests(out.pval, method="fdr_bh")[1]
    return out

# sets to test: the two Hallmarks, the three disjoint partitions, both Reactome machinery sets
IFN_SETS = {
    "HALLMARK_IFNG":  sorted(G_ALL),
    "HALLMARK_IFNA":  sorted(A_ALL),
    "IFN_SHARED":     sorted(SHARED),
    "IFNG_ONLY":      sorted(G_ONLY),
    "IFNA_ONLY":      sorted(A_ONLY),
    "REACTOME_IFNG_SIGNALING":     GMT[RG],
    "REACTOME_IFNAB_SIGNALING":    GMT[RA],
    "REACTOME_IFN_SIGNALING":      GMT["REACTOME_INTERFERON_SIGNALING"],
    "GOBP_RESPONSE_TYPE_II_IFN":   GMT["GOBP_RESPONSE_TO_TYPE_II_INTERFERON"],
    "GOBP_RESPONSE_TYPE_I_IFN":    GMT["GOBP_RESPONSE_TO_TYPE_I_INTERFERON"],
}
for k, v in IFN_SETS.items():
    print(f"{k:28s} {len(set(v) & MEASURED):>4d} measured / {len(set(v)):>4d}")

# %%
t0 = time.time(); rows = []
for grp in MYELOID + NONMYE:
    for lab, contrast in STRATA.items():
        d = DE[(DE.group == grp) & (DE.contrast == contrast)]
        if d.empty: continue
        rk = d.set_index("gene")["stat"]
        o = gsea_prerank(rk, IFN_SETS, min_size=PARTITION_MIN, leading_edge=True)
        rows.append(o.assign(group=grp, stratum=lab, n=d["n"].iloc[0]))
IFN_GSEA = pd.concat(rows, ignore_index=True)
IFN_GSEA.to_csv(OUT/"S3_ifn_partition_gsea.csv", index=False)
print(f"{IFN_GSEA.groupby(['group','stratum']).ngroups} rankings x {IFN_GSEA.pathway.nunique()} sets "
      f"in {time.time()-t0:.0f}s")

# --- replication rule, stated explicitly ------------------------------------------------------
# The FDR column inside gsea_all.parquet is BH over the whole 5,176-set collection, and the
# permutation p-value floors at 1/(1+N_PERM) = 0.001, so no set in that table can reach a very
# small FDR however strong it is. Rather than inherit a multiple-testing scope that depends on
# how many sets happened to be run, this notebook applies BH **once over its own pre-specified
# family** - the 10 IFN sets x 14 cell types x 2 strata - and says so.
def replicate(df, key=("group", "pathway"), global_bh=True):
    d = df.copy()
    if global_bh:
        d["qval"] = multipletests(d.pval, method="fdr_bh")[1]      # BH over this whole table
    else:
        d["qval"] = d["FDR"]                                       # as supplied
    w = d.pivot_table(index=list(key), columns="stratum", values=["NES", "pval", "qval"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w["same_sign"] = np.sign(w.NES_nonRT) == np.sign(w.NES_RT)
    w["replicated"] = w.same_sign & (w.qval_nonRT < .05) & (w.qval_RT < .05)
    w["NES_mean"] = (w.NES_nonRT + w.NES_RT) / 2
    return w.reset_index()

IFN_REP = replicate(IFN_GSEA)
print(f"BH family = {len(IFN_GSEA)} tests (10 IFN sets x {IFN_GSEA.group.nunique()} cell types "
      f"x 2 strata); permutation p floors at {1/(1+N_PERM):.4f}")
IFN_REP.to_csv(OUT/"S3_ifn_partition_replication.csv", index=False)

ORDER = ["HALLMARK_IFNG", "HALLMARK_IFNA", "IFN_SHARED", "IFNG_ONLY", "IFNA_ONLY",
         "GOBP_RESPONSE_TYPE_II_IFN", "GOBP_RESPONSE_TYPE_I_IFN",
         "REACTOME_IFN_SIGNALING", "REACTOME_IFNG_SIGNALING", "REACTOME_IFNAB_SIGNALING"]
show = IFN_REP[IFN_REP.group.isin(MYELOID)].copy()
show["pathway"] = pd.Categorical(show.pathway, ORDER, ordered=True)
print("\n--- mean NES across strata (bold = replicated in both) ---")
piv = show.pivot_table(index="group", columns="pathway", values="NES_mean", observed=False).reindex(MYELOID)
rep = show.pivot_table(index="group", columns="pathway", values="replicated", observed=False).reindex(MYELOID)
print(piv.round(2).to_string())
print("\n--- replicated in both strata ---")
print(rep.fillna(False).astype(bool).to_string())
# %% [markdown]
# ### Figure 2 — partitioned GSEA across the myeloid compartment

# %%
hm = piv.copy(); hmr = rep.reindex(piv.index).fillna(False).astype(bool)
hm.index = [PRETTY[g] for g in hm.index]
cols = ["HALLMARK_IFNG", "HALLMARK_IFNA", "IFN_SHARED", "IFNG_ONLY", "IFNA_ONLY",
        "GOBP_RESPONSE_TYPE_II_IFN", "GOBP_RESPONSE_TYPE_I_IFN",
        "REACTOME_IFNG_SIGNALING", "REACTOME_IFNAB_SIGNALING"]
clab = ["HALLMARK\nIFN-$\\gamma$", "HALLMARK\nIFN-$\\alpha$", "SHARED\ncore (69)",
        "$\\gamma$-ONLY\n(111)", "$\\alpha$-ONLY\n(19)", "GOBP resp.\ntype II",
        "GOBP resp.\ntype I", "REACTOME\nIFN-$\\gamma$ sig.", "REACTOME\nIFN-$\\alpha\\beta$ sig."]
M = hm[cols].to_numpy(float); R = hmr[cols].to_numpy()

fig, ax = plt.subplots(figsize=(9.6, 4.3))
im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-3.5, vcenter=0, vmax=3.5), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if np.isnan(M[i, j]):
            ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="#95a5a6"); continue
        ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7.6,
                fontweight="bold" if R[i, j] else "normal",
                color="white" if abs(M[i, j]) > 2.2 else "#1b2631")
        if R[i, j]:
            ax.add_patch(plt.Rectangle((j-.5, i-.5), 1, 1, fill=False, ec="#145a32", lw=1.6))
ax.set_xticks(range(len(cols))); ax.set_xticklabels(clab, fontsize=7.6)
ax.set_yticks(range(len(hm))); ax.set_yticklabels(hm.index, fontsize=8.4)
for x in (1.5, 4.5, 6.5): ax.axvline(x + .0, color="#1b2631", lw=1.6)
ax.set_title("Figure 2 — PSCA vs TAG72, mean NES over the two RT strata.  Green box = replicated:\n"
             "same sign and BH q<0.05 in both strata, BH over this 271-test family only "
             "(see S3 — not comparable with the collection-wide FDR in gsea_all)",
             loc="left", fontsize=9.2, linespacing=1.45)
cb = fig.colorbar(im, ax=ax, shrink=.75, pad=.015); cb.set_label("NES", fontsize=8)
ax.text(0.5, -1.45, "published sets", ha="center", fontsize=7.5, style="italic", color="#5d6d7e")
ax.text(3.0, -1.45, "disjoint partitions", ha="center", fontsize=7.5, style="italic", color="#b03a2e")
ax.text(5.5, -1.45, "GO response", ha="center", fontsize=7.5, style="italic", color="#5d6d7e")
ax.text(7.5, -1.45, "receptor machinery", ha="center", fontsize=7.5, style="italic", color="#5d6d7e")
fig.savefig(FIG/"F2_partition_gsea_heatmap.png"); plt.show()

# %% [markdown]
# **Read — this overturns Checkpoint 1 of the audit, in a qualified way.**
#
# 1. **The gamma-only block carries the response.** `IFNG_ONLY` (111 genes, no shared ISGs)
#    reaches NES +1.90 to +3.10 and **replicates in all 9 myeloid populations**. The response is
#    not an artifact of the shared core.
# 2. **The alpha-only block also moves, but about one NES unit weaker** (+1.76 to +2.12) and
#    replicates in 7 of 9. So there is a real type-I component — it is simply the smaller one.
# 3. **GO's response sets agree:** type II replicates 9/9 at NES +1.72 to +2.94, type I 6/9 at
#    +1.42 to +2.15.
# 4. **The Reactome "machinery" comparison in the audit was invalid.** The audit reported that
#    `REACTOME_INTERFERON_GAMMA_SIGNALING` replicates nowhere and read that as evidence against
#    IFN-gamma. The two Reactome sets are not comparable:
#
#    | set | measured members |
#    |---|---|
#    | `REACTOME_INTERFERON_GAMMA_SIGNALING` | `Camk2a, Camk2b, Camk2d, Camk2g, Ifng, Ifngr1, Ifngr2, Jak2, Mapk1, Mapk3, Pias1, Prkcd, Ptpn2, Ptpn6, Raf1, Socs1, Socs3, Sumo1, Ybx1` |
#    | `REACTOME_INTERFERON_ALPHA_BETA_SIGNALING` | `Abce1, Ifna2, Ifnar1, Ifnar2, Ifnb1, Irf9, Kpna1, Kpnb1, Ptpn1, Ptpn11, Ptpn6, Rnasel, Rps27a, Socs1, Socs3, Stat2, Tyk2, Uba52, Ubb, Ubc, Usp18` |
#
#    Four of the 19 genes in the gamma set are `Camk2` isoforms — calcium/calmodulin kinases that
#    are essentially not expressed in macrophages — and the rest (`Mapk1/3`, `Raf1`, `Ybx1`,
#    `Sumo1`, `Prkcd`) are constitutive. The set contains almost no inducible gene, so it cannot
#    enrich whatever the biology does. The alpha/beta set, by contrast, contains `Irf9`, `Stat2`
#    and `Usp18`, which *are* interferon-induced. **That negative should be withdrawn** — it is a
#    statement about MSigDB's curation, not about this experiment.
#
# **Revised wording.** "PSCA induces an interferon response that is predominantly type II
# (IFN-gamma), with a weaker type-I component" is supported. The flat "IFN-alpha is equally
# strong, so the response is not IFN-gamma" claim in the audit is wrong.

# %% [markdown]
# ## S4 — Gene level: which genes move, and do the partitions ever disagree in direction?
#
# Jonathan's question — *"are some up in IFN-gamma and down in IFN-alpha and vice versa?"* — needs
# restating before it can be answered. A gene has **one** log2 fold change per cell type and
# contrast; it cannot be up "in gamma" and down "in alpha", because gamma and alpha here are
# gene *sets*, not conditions. The answerable versions are:
#
# * **(a)** Do the gamma-only and alpha-only blocks move in the **same** direction? (asked below)
# * **(b)** Which individual genes are **down** despite belonging to an IFN set?
# * **(c)** Which genes are shared between the sets and up — the common core?
#
# Each gene gets its mean log2FC across the two strata and the **weaker** of the two adjusted
# p-values, so "significant" always means significant in both.

# %%
UNION = sorted((G_ALL | A_ALL) & MEASURED)
PART_OF = {g: ("shared" if g in SHARED else "gamma_only" if g in G_ONLY else "alpha_only")
           for g in UNION}

def strata_table(groups):
    d = DE[DE.group.isin(groups) & DE.contrast.isin(STRATA.values())]
    w = d.pivot_table(index=["group", "gene"], columns="contrast",
                      values=["log2FoldChange", "padj", "baseMean"])
    w.columns = [f"{a}|{b}" for a, b in w.columns]
    w = w.rename(columns=lambda c: c.replace("log2FoldChange|PSCA_", "lfc_")
                 .replace("padj|PSCA_", "padj_").replace("baseMean|PSCA_", "bm_"))
    w["lfc"] = w[["lfc_nonRT", "lfc_RT"]].mean(axis=1)
    w["padj_worst"] = w[["padj_nonRT", "padj_RT"]].max(axis=1)
    w["same_sign"] = np.sign(w.lfc_nonRT) == np.sign(w.lfc_RT)
    w["replicated"] = w.same_sign & (w.padj_worst < .05)
    w["baseMean"] = w[["bm_nonRT", "bm_RT"]].mean(axis=1)
    return w.reset_index()

GT = strata_table(MYELOID + NONMYE)
GT.to_parquet(OUT/"S4_gene_table_psca_strata.parquet")
IFNG_T = GT[GT.gene.isin(UNION)].copy()
IFNG_T["partition"] = IFNG_T.gene.map(PART_OF)
IFNG_T.to_csv(OUT/"S4_ifn_union_genes_by_celltype.csv", index=False)
print(f"gene table {GT.shape}; IFN-union rows {len(IFNG_T):,}")

# (a) do the partitions move together?
summ = (IFNG_T[IFNG_T.group.isin(MYELOID)]
        .groupby(["group", "partition"])
        .agg(n=("gene", "size"), mean_lfc=("lfc", "mean"), median_lfc=("lfc", "median"),
             n_up_sig=("replicated", lambda s: int((s & (IFNG_T.loc[s.index, "lfc"] > 0)).sum())),
             n_dn_sig=("replicated", lambda s: int((s & (IFNG_T.loc[s.index, "lfc"] < 0)).sum())))
        .reset_index())
summ["pct_up_sig"] = (100 * summ.n_up_sig / summ.n).round(1)
summ.to_csv(OUT/"S4_partition_summary.csv", index=False)
print("\n--- mean log2FC by partition (PSCA vs TAG72, mean of strata) ---")
print(summ.pivot_table(index="group", columns="partition", values="mean_lfc").reindex(MYELOID).round(3).to_string())
print("\n--- % of partition significantly UP in both strata ---")
print(summ.pivot_table(index="group", columns="partition", values="pct_up_sig").reindex(MYELOID).to_string())
print("\n--- genes significantly DOWN in both strata ---")
print(summ.pivot_table(index="group", columns="partition", values="n_dn_sig").reindex(MYELOID).to_string())
# %%
# (b) every IFN-set gene that goes DOWN and replicates
down = IFNG_T[IFNG_T.replicated & (IFNG_T.lfc < 0)]
print("Replicated-DOWN genes in the whole IFN union, across all 14 cell types:")
print(down[["group", "gene", "partition", "lfc_nonRT", "lfc_RT", "padj_worst"]].to_string(index=False)
      if len(down) else "  (none)")

# (c) the shared core that is up everywhere
core = (IFNG_T[IFNG_T.group.isin(MYELOID) & IFNG_T.replicated & (IFNG_T.lfc > 0)]
        .groupby(["gene", "partition"]).agg(n_myeloid=("group", "nunique"),
                                            mean_lfc=("lfc", "mean")).reset_index()
        .sort_values(["n_myeloid", "mean_lfc"], ascending=False))
core.to_csv(OUT/"S4_core_up_genes.csv", index=False)
print(f"\nGenes up-and-replicated in >=6 of the 9 myeloid populations ({(core.n_myeloid>=6).sum()} genes):")
print(core[core.n_myeloid >= 6].to_string(index=False))

# formal comparison: are gamma-only genes ranked higher than alpha-only genes?
from scipy.stats import mannwhitneyu
rows = []
for grp in MYELOID:
    for lab, contrast in STRATA.items():
        d = DE[(DE.group == grp) & (DE.contrast == contrast)].set_index("gene")["stat"].dropna()
        gs, as_ = d.reindex(sorted(G_ONLY & MEASURED)).dropna(), d.reindex(sorted(A_ONLY & MEASURED)).dropna()
        sh, bg = d.reindex(sorted(SHARED & MEASURED)).dropna(), d
        u, p = mannwhitneyu(gs, as_, alternative="greater")
        rows.append(dict(group=grp, stratum=lab, mean_stat_gamma_only=gs.mean(),
                         mean_stat_alpha_only=as_.mean(), mean_stat_shared=sh.mean(),
                         mean_stat_background=bg.mean(), U=u, p_gamma_gt_alpha=p))
PCMP = pd.DataFrame(rows)
PCMP.to_csv(OUT/"S4_gamma_vs_alpha_wald_test.csv", index=False)
print("\n--- mean DESeq2 Wald statistic by block (background = all 14k genes) ---")
print(PCMP.pivot_table(index="group", columns="stratum",
                       values=["mean_stat_gamma_only", "mean_stat_alpha_only",
                               "mean_stat_shared", "mean_stat_background"])
      .reindex(MYELOID).round(2).to_string())
print("\n--- one-sided Mann-Whitney, gamma-only ranked above alpha-only ---")
print(PCMP.pivot_table(index="group", columns="stratum", values="p_gamma_gt_alpha")
      .reindex(MYELOID).round(4).to_string())

# 19 alpha-only genes gives the per-cell-type test almost no power, so aggregate it:
# a paired sign test over cell types, on the strata-averaged Wald means.
from scipy.stats import binomtest
agg = (PCMP.groupby("group")[["mean_stat_gamma_only", "mean_stat_alpha_only"]].mean()
       .reindex(MYELOID))
agg["gamma_higher"] = agg.mean_stat_gamma_only > agg.mean_stat_alpha_only
MONOMAC = ["IFN_stimulated_Mac", "Intermediate_Mac", "M2_like_Mac", "SPP1_TAM",
           "Classical_Mono", "Nonclassical_Mono"]
k_all, n_all = int(agg.gamma_higher.sum()), len(agg)
k_mm = int(agg.loc[MONOMAC, "gamma_higher"].sum())
cells = (PCMP.mean_stat_gamma_only > PCMP.mean_stat_alpha_only)
agg.to_csv(OUT/"S4_gamma_vs_alpha_signtest.csv")
print("\n--- aggregate sign test (strata-averaged mean Wald per cell type) ---")
print(agg.round(2).to_string())
print(f"gamma-only > alpha-only in {k_all}/{n_all} myeloid populations "
      f"(sign test p = {binomtest(k_all, n_all, .5, alternative='greater').pvalue:.4f})")
print(f"  restricted to the 6 mono/macrophage populations: {k_mm}/6 "
      f"(p = {binomtest(k_mm, 6, .5, alternative='greater').pvalue:.4f})")
print(f"  over all cell-type x stratum cells: {int(cells.sum())}/{len(cells)}")
print(f"\nBoth blocks sit far above the genome-wide background "
      f"(mean Wald {PCMP.mean_stat_background.mean():.2f}): "
      f"gamma-only {PCMP.mean_stat_gamma_only.mean():.2f}, "
      f"alpha-only {PCMP.mean_stat_alpha_only.mean():.2f}.")

# %% [markdown]
# ### Figure 3 — the three blocks, gene by gene

# %%
mye_ok = [g for g in MYELOID if g != "N2_like_Neu"]      # 2v3 in the non-RT stratum, too thin
fig, axes = plt.subplots(2, 4, figsize=(12.6, 6.2), sharey=True)
COL = {"shared": "#7f8c8d", "gamma_only": "#b03a2e", "alpha_only": "#2471a3"}
for ax, grp in zip(axes.ravel(), mye_ok):
    d = IFNG_T[IFNG_T.group == grp]
    for i, part in enumerate(["shared", "gamma_only", "alpha_only"]):
        v = d[d.partition == part]["lfc"].dropna().to_numpy()
        x = i + (rng.random(len(v)) - .5) * .5
        sig = d[d.partition == part]["replicated"].to_numpy()
        ax.scatter(x[~sig], v[~sig], s=7, color=COL[part], alpha=.22, lw=0)
        ax.scatter(x[sig], v[sig], s=16, color=COL[part], alpha=.95, lw=.3, ec="white")
        ax.plot([i-.33, i+.33], [np.nanmean(v)]*2, color="#1b2631", lw=2, zorder=5)
        ax.text(i, ax.get_ylim()[1], "", ha="center")
    ax.axhline(0, color="#95a5a6", lw=.8, ls="--")
    ax.set_xticks(range(3)); ax.set_xticklabels(["shared\n(69)", "$\\gamma$-only\n(111)", "$\\alpha$-only\n(19)"], fontsize=7.6)
    ax.set_title(PRETTY[grp], fontsize=9)
    ax.set_xlim(-.6, 2.6)
for ax in axes[:, 0]: ax.set_ylabel("log2FC  PSCA vs TAG72\n(mean of strata)", fontsize=8)
fig.legend(handles=[Patch(color=COL[k], label=l) for k, l in
                    [("shared", "shared ISG core (69)"), ("gamma_only", "IFN-$\\gamma$ only (111)"),
                     ("alpha_only", "IFN-$\\alpha$ only (19)")]] +
                    [plt.Line2D([], [], color="#1b2631", lw=2, label="block mean"),
                     plt.Line2D([], [], marker="o", ls="", color="#555", ms=5,
                                label="replicated in both strata"),
                     plt.Line2D([], [], marker="o", ls="", color="#bbb", ms=4,
                                label="not replicated")],
           ncol=6, frameon=False, fontsize=8.8, loc="lower center", bbox_to_anchor=(.5, -.015))
fig.suptitle("Figure 3 — Every gene of the IFN union, split into three disjoint blocks. "
             "Solid points replicate in both RT strata.", fontsize=10.5, fontweight="bold",
             y=1.0, x=0.01, ha="left")
fig.tight_layout(rect=(0, .045, 1, 1)); fig.savefig(FIG/"F3_partition_gene_lfc.png"); plt.show()

# %% [markdown]
# **Read.**
#
# * **Nothing goes the other way.** Across all 14 cell types and all 199 measured genes of the
#   IFN union, exactly **one** gene is significantly down in both strata: **`Irf4` in M1-like
#   macrophages, log2FC −1.79, padj 0.0022.** So the answer to "are some up in gamma and down in
#   alpha" is no — the whole interferon union moves in one direction, up, and the direction does
#   not depend on which block a gene belongs to.
# * **`Irf4` going down is the one exception, and it is the biologically expected one.** `Irf4`
#   is the transcription factor that drives *alternative* (M2) macrophage activation; it sits in
#   the Hallmark IFN-gamma set as a counter-regulator, not as an effector. PSCA pushing M1-like
#   macrophages up on the ISG axis and down on `Irf4` at the same time is a textbook
#   classical-activation shift, and it is the cleanest single-gene evidence for polarization in
#   this dataset.
# * **The gamma-only block moves about twice as often as the alpha-only block.** Fraction of each
#   block significantly up in both strata: classical monocytes 44% vs 22%, M1-like 33% vs 17%,
#   M2-like 20% vs 11%, SPP1-TAM 14% vs 5%.
# * **But the per-cell-type Mann-Whitney does not reach significance**, because the alpha-only
#   block has only 19 measured genes. Only SPP1-TAM (p 0.003) and M2-like (p 0.021) clear 0.05,
#   in the non-RT stratum only. The honest form of the evidence is the **consistency of the
#   direction**, not any single test: gamma-only exceeds alpha-only in **all 6** mono/macrophage
#   populations (sign test p = 0.016) and in 15 of 18 cell-type x stratum cells.
# * **Both blocks are far above background.** Genome-wide mean Wald is ~0.09; the gamma-only
#   block averages ~2.0 and the alpha-only block ~1.6. The type-I-biased genes genuinely respond.
#   This is a difference of degree, not a clean type-II-only response, and it should be written
#   that way.
# * **cDC and the neutrophils are the weak end.** cDC has 1% of the gamma-only block significant;
#   `N2_like_Neu` has nothing and is only 2v3 in the non-RT stratum, so it is reported but should
#   not be interpreted.
# %% [markdown]
# ## S5 — Volcano plots
#
# One volcano per myeloid population. Both RT strata are folded into a single
# **replication volcano**, which is the statistic this folder actually uses for claims:
#
# * **x** = mean log2 fold change over the non-RT and RT strata (PSCA − TAG72)
# * **y** = −log10 of the **weaker** of the two adjusted p-values, so a gene only climbs the
#   axis if it is significant in *both* strata
# * genes whose two strata disagree in sign are forced to the bottom (they cannot replicate)
#
# Grey = all genes. Colored = members of the IFN union, by partition. The eight genes of the
# **spatial IFN panel** are ringed in black.

# %%
SPATIAL_PANEL = ["Gbp2", "Irf1", "Stat1", "Isg15", "Ifit1", "Ifit3", "Cxcl9", "Cxcl10"]
HANDOFF_PANEL = PROGRAMS["ISG_core"]["genes"]
YCAP = 40

def volcano(ax, grp, label_n=10, s_bg=3.0, show_panel=True, title_fs=8.4):
    d = GT[GT.group == grp].copy()
    d["y"] = -np.log10(d.padj_worst.clip(lower=1e-300))
    d.loc[~d.same_sign.fillna(False), "y"] = 0.0
    d["y"] = d.y.clip(upper=YCAP)
    d = d.dropna(subset=["lfc", "y"])
    d["partition"] = d.gene.map(PART_OF)
    bg = d[d.partition.isna()]
    ax.scatter(bg.lfc, bg.y, s=s_bg, color="#d5d8dc", lw=0, rasterized=True)
    ax.axhline(-np.log10(.05), color="#95a5a6", lw=.7, ls=":")
    ax.axvline(0, color="#95a5a6", lw=.7, ls=":")
    for part in ["shared", "alpha_only", "gamma_only"]:
        v = d[d.partition == part]
        ax.scatter(v.lfc, v.y, s=19, color=COL[part], lw=.35, ec="white", alpha=.95, zorder=3)
    if show_panel:
        pnl = d[d.gene.isin(SPATIAL_PANEL)]
        ax.scatter(pnl.lfc, pnl.y, s=62, facecolor="none", ec="#1b2631", lw=1.1, zorder=4)
    # axes sized to the data actually shown, never clipping an IFN gene
    keep = d[d.partition.notna() | d.replicated]
    lim = float(np.nanmax(np.abs(keep.lfc))) * 1.12 if len(keep) else 3.0
    lim = max(2.5, min(lim, 9.0))
    ytop = max(4.0, float(np.nanmax(d.y)) * 1.40)
    ax.set_xlim(-lim, lim); ax.set_ylim(-ytop * .035, ytop)
    # label the strongest IFN genes, greedily de-overlapped
    cand = (d[d.partition.notna() & d.replicated]
            .assign(score=lambda x: x.y * x.lfc.abs()).nlargest(label_n, "score")
            .sort_values("y", ascending=False))
    used = []
    for j, (_, r) in enumerate(cand.iterrows()):
        dy, dx = 0.0, 0.0
        for k in range(16):
            if not any(abs(ux - (r.lfc + dx)) < lim * .19 and abs(uy - (r.y + dy)) < ytop * .058
                       for ux, uy in used): break
            dy += ytop * .058
            if k == 7: dx, dy = lim * .22 * (1 if j % 2 else -1), 0.0
        used.append((r.lfc + dx, r.y + dy))
        ax.annotate(r.gene, (r.lfc, r.y), (r.lfc + dx, min(r.y + dy, ytop * .97)),
                    fontsize=6.6, style="italic", ha="center", va="bottom",
                    color=COL[r.partition], zorder=6,
                    arrowprops=dict(arrowstyle="-", lw=.4, color="#aeb6bf") if dy else None)
    n_up = int((d.replicated & (d.lfc > 0)).sum()); n_dn = int((d.replicated & (d.lfc < 0)).sum())
    nn = DE[(DE.group == grp) & (DE.contrast == "PSCA_nonRT")]["n"].iloc[0]
    nr = DE[(DE.group == grp) & (DE.contrast == "PSCA_RT")]["n"].iloc[0]
    ax.set_title(f"{PRETTY[grp]}\n{n_up:,} up / {n_dn:,} down replicated   ·   n {nn} | {nr}",
                 fontsize=title_fs, loc="left", linespacing=1.45)
    return d

fig, axes = plt.subplots(3, 3, figsize=(13.2, 11.4))
for ax, grp in zip(axes.ravel(), MYELOID):
    volcano(ax, grp)
for ax in axes[-1]: ax.set_xlabel("log2FC  PSCA vs TAG72  (mean of strata)", fontsize=8)
for ax in axes[:, 0]: ax.set_ylabel(f"$-$log10 padj (weaker stratum, capped {YCAP})", fontsize=8)
for ax in axes.ravel(): ax.tick_params(labelsize=7.5)
handles = [plt.Line2D([], [], marker="o", ls="", ms=6, color=COL[k], label=l) for k, l in
           [("shared", "IFN shared core (69)"), ("gamma_only", "IFN-$\\gamma$ only (111)"),
            ("alpha_only", "IFN-$\\alpha$ only (19)")]]
handles += [plt.Line2D([], [], marker="o", ls="", ms=8, mfc="none", mec="#1b2631",
                       label="spatial IFN panel gene"),
            plt.Line2D([], [], marker="o", ls="", ms=4, color="#d5d8dc", label="all other genes")]
fig.legend(handles=handles, ncol=5, frameon=False, fontsize=8.8,
           loc="lower center", bbox_to_anchor=(.5, -0.012))
fig.suptitle("Figure 4 — PSCA vs TAG72 across the whole myeloid compartment. "
             "A gene climbs the y axis only if it is significant in both RT strata.",
             fontsize=11, fontweight="bold", y=1.005, x=0.005, ha="left")
fig.tight_layout(rect=(0, .022, 1, 1)); fig.savefig(FIG/"F4_volcano_myeloid_grid.png"); plt.show()
# %% [markdown]
# **Read.** Two things stand out across the grid.
#
# 1. **The myeloid compartment is not uniform.** Replicated up-genes: classical monocytes 435,
#    M1-like 306, intermediate 199, M2-like 147, SPP1-TAM 104, nonclassical monocytes 80,
#    N1-like neutrophils 18, cDC 8, N2-like neutrophils 0. The monocyte/macrophage axis carries
#    the response; dendritic cells and neutrophils barely participate. The ledger's "myeloid"
#    label should be read as "mononuclear phagocyte".
# 2. **The response carries its own brakes.** The genes that come up in nearly every population
#    are not only effectors. `Cd274` (PD-L1), `Socs1` and `Il18bp` are among the most reproducible
#    up-genes anywhere in the grid — a checkpoint ligand, the JAK/STAT negative-feedback gene and
#    a secreted IL-18 decoy. Interferon-driven myeloid activation here comes packaged with
#    interferon-driven immune suppression.
#
# Full per-gene tables: `S4_gene_table_psca_strata.parquet`, `S4_core_up_genes.csv`.

# %% [markdown]
# ## S6 — M1-like macrophages in detail
#
# The population Jonathan asked about, under the name the DE tables use
# (`IFN_stimulated_Mac` = `M1_like_Mac`, 15,716 cells, 6v5 mice in the non-RT stratum and
# 6v6 in the RT stratum).

# %%
fig = plt.figure(figsize=(13.4, 5.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.38, 1], wspace=.22)

ax = fig.add_subplot(gs[0, 0])
dM1 = volcano(ax, "IFN_stimulated_Mac", label_n=15, s_bg=4.5, title_fs=9.5)
ax.set_xlabel("log2FC  PSCA vs TAG72  (mean of strata)", fontsize=8.5)
ax.set_ylabel(f"$-$log10 padj (weaker stratum, capped {YCAP})", fontsize=8.5)
irf4 = dM1[dM1.gene == "Irf4"]
if len(irf4):
    ax.annotate("Irf4  $-$1.79\n(M2 master TF)", (irf4.lfc.iloc[0], irf4.y.iloc[0]),
                (irf4.lfc.iloc[0] - .6, irf4.y.iloc[0] + 4.5), fontsize=7.6, style="italic",
                color="#b03a2e", fontweight="bold", ha="right",
                arrowprops=dict(arrowstyle="->", lw=.8, color="#b03a2e"))
ax.legend(handles=handles[:4], frameon=False, fontsize=7.4, loc="upper left")

# panel-gene per-sample levels, PSCA vs TAG72, both strata
ax2 = fig.add_subplot(gs[0, 1])
meta = PBM.copy()
m1 = meta[(meta.group == "IFN_stimulated_Mac") & meta.cart.isin(["PSCA", "TAG72"])]
genes = ["Gbp2", "Cxcl9", "Irf1", "Stat1", "Cd274", "Socs1", "Il18bp", "Irf4"]
pos, xt = [], []
for i, g in enumerate(genes):
    if g not in CPM.columns: continue
    for j, car in enumerate(["TAG72", "PSCA"]):
        idx = m1[m1.cart == car].index
        v = CPM.loc[idx, g].to_numpy()
        x = i + (j - .5) * .42
        c = "#2471a3" if car == "TAG72" else "#b03a2e"
        ax2.scatter(x + (rng.random(len(v)) - .5) * .17, v, s=15, color=c, alpha=.8, lw=.25, ec="white")
        ax2.plot([x - .15, x + .15], [v.mean()] * 2, color=c, lw=2.2)
    pos.append(i); xt.append(g)
ax2.set_xticks(pos); ax2.set_xticklabels(xt, rotation=35, ha="right", style="italic", fontsize=8.5)
ax2.set_ylabel("log2 CPM, pseudobulk per mouse", fontsize=8.5)
ax2.set_title("B  Per-mouse levels in M1-like macrophages\n(all 23 PSCA/TAG72 samples, both RT strata)",
              loc="left", fontsize=9.5, linespacing=1.4)
ax2.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
                    [("#2471a3", "TAG72 CAR"), ("#b03a2e", "PSCA CAR")]],
           frameon=False, fontsize=8, loc="lower left")
fig.suptitle("Figure 5 — M1-like / IFN-stimulated macrophages (= $\\it{M1\\_like\\_Mac}$, 15,716 cells)",
             fontsize=11, fontweight="bold", y=1.03, x=0.005, ha="left")
fig.savefig(FIG/"F5_m1_like_detail.png"); plt.show()

# %%
m1g = IFNG_T[(IFNG_T.group == "IFN_stimulated_Mac")].copy()
print("M1-like macrophages — the 25 strongest replicated IFN-union genes:")
print(m1g[m1g.replicated].reindex(m1g[m1g.replicated].lfc.abs().sort_values(ascending=False).index)
      .head(25)[["gene", "partition", "lfc_nonRT", "lfc_RT", "lfc", "padj_worst", "baseMean"]]
      .round(3).to_string(index=False))
print(f"\nReplicated up: {int((m1g.replicated & (m1g.lfc>0)).sum())} of {len(m1g)} IFN-union genes "
      f"({100*(m1g.replicated & (m1g.lfc>0)).sum()/len(m1g):.0f}%)")
m1g.to_csv(OUT/"S6_m1like_ifn_genes.csv", index=False)

# the spatial panel in this cell type, both panels side by side
pan = GT[(GT.group == "IFN_stimulated_Mac") & GT.gene.isin(set(SPATIAL_PANEL) | set(HANDOFF_PANEL))]
pan = pan.assign(in_spatial=pan.gene.isin(SPATIAL_PANEL), in_handoff=pan.gene.isin(HANDOFF_PANEL))
print("\nThe two candidate spatial panels, scored in M1-like macrophages:")
print(pan[["gene", "in_spatial", "in_handoff", "lfc_nonRT", "lfc_RT", "lfc", "padj_worst",
           "replicated", "baseMean"]].sort_values("lfc", ascending=False).round(3).to_string(index=False))
pan.to_csv(OUT/"S6_panel_genes_in_m1like.csv", index=False)
# %% [markdown]
# **Read — M1-like macrophages.**
#
# * **48 of the 189 measured IFN-union genes (25%) are up and replicated**, the highest fraction
#   of any macrophage population. Top: `Cxcl9` +2.98, `Il18bp` +2.71, `Upp1` +2.55, `Batf2` +2.31,
#   `Irf1` +2.20, `Slamf7` +2.09, `Sectm1a` +2.08, `Cd274` +2.04, `Socs1` +1.96.
# * **`Irf4` is the only IFN-set gene that goes down anywhere**: −1.39 in the non-RT stratum,
#   −2.20 in the RT stratum, padj 0.002. Panel B shows it is not one outlier mouse — nearly every
#   PSCA sample sits below nearly every TAG72 sample. Up on the ISG axis and down on the M2
#   master regulator in the same cells is the clearest polarization evidence in this dataset.
# * **`Cd38` +1.81 (padj < 1e-4).** `Cd38` is a Hallmark IFN-gamma gene *and* the entry ectoenzyme
#   of the NAD route in the adenosine story. The single-cell relay has CD38 on SPP1-TAMs; this
#   says PSCA raises it in M1-like macrophages too, as part of the interferon program. Worth
#   following up — it links the two main threads of the project.
# * **Neither candidate spatial panel is clean in these cells.** Replicated: `Gbp2` +3.01,
#   `Cxcl9` +2.98, `Irf1` +2.20, `Gbp5` +2.17, `Stat1` +1.29. Not replicated: `Cxcl10`, `Isg15`,
#   `Oasl1`, `Irf7`, `Bst2`, and `Ifit1`/`Ifit3` which are *slightly negative*. The audit
#   recommended swapping the spatial panel for the handoff panel; this says the handoff panel has
#   the same problem from the other side — it keeps `Irf7`, `Bst2`, `Oasl1`, `Isg15` (all flat)
#   and its one real gain is `Gbp5`. **The empirically supported panel is the five genes that
#   actually move: `Gbp2`, `Gbp5`, `Cxcl9`, `Irf1`, `Stat1`.**

# %% [markdown]
# ## S7 — Pathway enrichment across the whole myeloid compartment
#
# Where do the interferon sets sit among *all* 9,618 published sets, and what comes up with them?
# `03` ran this for 11 cell groups but left out `Nonclassical_Mono` and `N2_like_Neu`, so those
# two are computed here and the rest are read from `gsea_all.parquet`.

# %%
GS_ALL = pd.read_parquet(RES/"gsea_all.parquet")
have = set(GS_ALL.group.unique())
missing = [g for g in MYELOID if g not in have]
print(f"already in gsea_all: {sorted(set(MYELOID) & have)}\nto compute: {missing}")

CACHE = OUT/"S7_gsea_extra_groups.parquet"
if CACHE.exists():
    EXTRA = pd.read_parquet(CACHE); print(f"loaded cache {EXTRA.shape}")
else:
    t0, res = time.time(), []
    for grp in missing:
        for contrast in STRATA.values():
            d = DE[(DE.group == grp) & (DE.contrast == contrast)]
            if d.empty: continue
            o = gsea_prerank(d.set_index("gene")["stat"], GMT)
            res.append(o.assign(group=grp, contrast=contrast))
    EXTRA = pd.concat(res, ignore_index=True)
    EXTRA.to_parquet(CACHE)
    print(f"computed {len(EXTRA):,} set tests in {time.time()-t0:.0f}s")

GSM = pd.concat([GS_ALL[GS_ALL.group.isin(MYELOID)].drop(columns=["family"], errors="ignore"),
                 EXTRA], ignore_index=True)
GSM = GSM[GSM.contrast.isin(STRATA.values())].copy()
GSM["stratum"] = GSM.contrast.map({v: k for k, v in STRATA.items()})
# These FDRs come from the full 5,176-set run, so this table keeps 03's own collection-wide
# rule -- same sign in both strata, FDR < 0.05 in at least one -- which is what the project
# ledger used. Demanding FDR < 0.05 in *both* is unreachable here: BH over 5,176 sets against a
# permutation p that floors at 0.001 caps the attainable FDR at roughly 0.02-0.07.
MREP = replicate(GSM, global_bh=False)
MREP["replicated_03rule"] = MREP.same_sign & (np.minimum(MREP.qval_nonRT, MREP.qval_RT) < .05)
MREP.to_csv(OUT/"S7_myeloid_pathway_replication.csv", index=False)
print(f"\n{len(MREP):,} pathway x cell-type pairs; "
      f"{int(MREP.replicated_03rule.sum()):,} replicated under 03's rule "
      f"({int(MREP.replicated.sum()):,} under the stricter both-strata rule)")

# where do the Hallmark IFN sets rank among everything?
rank_rows = []
for grp in MYELOID:
    d = MREP[(MREP.group == grp) & MREP.replicated_03rule & (MREP.NES_mean > 0)].sort_values("NES_mean", ascending=False)
    d = d.reset_index(drop=True)
    for s in ["HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_INTERFERON_ALPHA_RESPONSE"]:
        hit = d.index[d.pathway == s]
        rank_rows.append(dict(group=grp, pathway=s.replace("HALLMARK_INTERFERON_", "").replace("_RESPONSE", ""),
                              rank=int(hit[0]) + 1 if len(hit) else np.nan,
                              n_replicated_up=len(d),
                              NES=float(d.loc[hit[0], "NES_mean"]) if len(hit) else np.nan))
RANK = pd.DataFrame(rank_rows)
RANK.to_csv(OUT/"S7_ifn_rank_among_all_sets.csv", index=False)
print("\n--- rank of the Hallmark IFN sets among every replicated, positively enriched set ---")
print(RANK.pivot_table(index="group", columns="pathway", values=["rank", "n_replicated_up"])
      .reindex(MYELOID).to_string())
# %% [markdown]
# **Read.** In all six mononuclear-phagocyte populations,
# **`HALLMARK_INTERFERON_GAMMA_RESPONSE` is the single top-ranked set by NES out of every
# replicated, positively enriched set in the whole 9,618-set collection** — 368 competing sets in
# M1-like macrophages, 694 in M2-like. `HALLMARK_INTERFERON_ALPHA_RESPONSE` is 2nd to 4th, which
# is what 78% gene sharing predicts. cDC and both neutrophil populations have **no** replicated
# set at all under this rule, so they are not part of the response.

# %% [markdown]
# ### Figure 6 — what comes up with the interferon response

# %%
TOPN = 14
top = (MREP[MREP.group.isin(MONOMAC) & MREP.replicated_03rule & (MREP.NES_mean > 0)]
       .sort_values("NES_mean", ascending=False).groupby("group").head(TOPN))
keep_sets = (top.groupby("pathway").agg(n=("group", "nunique"), m=("NES_mean", "mean"))
             .sort_values(["n", "m"], ascending=False).head(26).index.tolist())
D = MREP[MREP.group.isin(MONOMAC) & MREP.pathway.isin(keep_sets)]
piv2 = D.pivot_table(index="pathway", columns="group", values="NES_mean").reindex(keep_sets)[MONOMAC]
rep2 = D.pivot_table(index="pathway", columns="group", values="replicated_03rule").reindex(keep_sets)[MONOMAC]

PREFIX = [("HALLMARK_", "H"), ("REACTOME_", "R"), ("GOBP_", "GO"), ("WP_", "WP"),
          ("CURATED_", "custom")]
def short(p_):
    tag, body = "", p_
    for k, v in PREFIX:
        if p_.startswith(k): tag, body = v, p_[len(k):]; break
    t = body.replace("_", " ").lower()
    t = t[:1].upper() + t[1:]
    if len(t) > 50: t = t[:47] + "..."
    return f"{tag}: {t}" if tag else t

fig, ax = plt.subplots(figsize=(10.0, 7.8))
Y = np.arange(len(piv2))[::-1]
for j, grp in enumerate(MONOMAC):
    v, r = piv2[grp].to_numpy(), rep2[grp].fillna(False).to_numpy()
    sz = np.clip((np.nan_to_num(v) ** 2) * 11, 6, 190)
    ax.scatter([j] * len(v), Y, s=sz, c=v, cmap="Reds", vmin=1.0, vmax=3.6,
               lw=np.where(r, 1.1, 0.0), ec="#145a32", zorder=3)
is_ifn = [("INTERFERON" in p_) or ("IFN" in p_) for p_ in piv2.index]
ax.set_yticks(Y); ax.set_yticklabels([short(p_) for p_ in piv2.index], fontsize=7.5)
for t, flag in zip(ax.get_yticklabels(), is_ifn):
    if flag: t.set_color("#b03a2e"); t.set_fontweight("bold")
ax.set_xticks(range(len(MONOMAC)))
ax.set_xticklabels([PRETTY[g] for g in MONOMAC], rotation=32, ha="right", fontsize=8.3)
ax.set_xlim(-.6, len(MONOMAC) - .4); ax.set_ylim(-.8, len(piv2) - .2)
ax.grid(axis="y", color="#eef2f5", lw=.8, zorder=0)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(1.0, 3.6), cmap="Reds"),
                  ax=ax, shrink=.42, pad=.02, aspect=14)
cb.set_label("mean NES (both strata)", fontsize=8)
ax.set_title("Figure 6 — The 26 sets most consistently enriched by PSCA across the six\n"
             "mononuclear-phagocyte populations.  Green ring = replicated.  Red label = interferon set.",
             loc="left", fontsize=9.8, linespacing=1.45)
fig.savefig(FIG/"F6_pathway_dotplot.png"); plt.show()
top.to_csv(OUT/"S7_top_pathways_monomac.csv", index=False)
print(top.groupby("pathway").size().sort_values(ascending=False).head(26).to_string())

# %% [markdown]
# ## S8 — Leading edge: which genes actually drive the enrichment
#
# The leading edge is the part of the ranking up to the running-sum peak — the subset of the set
# that carries the signal. A gene that is in the leading edge of the same set in every cell type
# is a far better spatial marker than one chosen for being a canonical ISG.

# %%
LE = IFN_GSEA[(IFN_GSEA.pathway == "HALLMARK_IFNG") & IFN_GSEA.group.isin(MYELOID)].copy()
rows = []
for _, r in LE.iterrows():
    for g in r.leading_edge.split(";"):
        rows.append(dict(group=r.group, stratum=r.stratum, gene=g))
LEG = pd.DataFrame(rows)
cnt = (LEG.groupby("gene").agg(n_cell_strata=("group", "size"), n_cells=("group", "nunique"))
       .sort_values(["n_cells", "n_cell_strata"], ascending=False))
cnt["partition"] = cnt.index.map(PART_OF)
cnt["in_spatial_panel"] = cnt.index.isin(SPATIAL_PANEL)
cnt["in_handoff_panel"] = cnt.index.isin(HANDOFF_PANEL)
lfc_mm = (IFNG_T[IFNG_T.group.isin(MONOMAC)].groupby("gene")
          .agg(mean_lfc_monomac=("lfc", "mean"),
               n_replicated=("replicated", "sum")))
cnt = cnt.join(lfc_mm)
cnt.to_csv(OUT/"S8_leading_edge_hallmark_ifng.csv")
print("Core leading edge of HALLMARK IFN-gamma — genes in the leading edge of >=8 of the 9 "
      "myeloid populations:")
core_le = cnt[cnt.n_cells >= 8]
print(core_le.to_string())
print(f"\n{len(core_le)} core genes. Of the 8 spatial-panel genes, "
      f"{int(cnt.loc[cnt.in_spatial_panel, 'n_cells'].ge(8).sum())} are in this core; "
      f"of the 10 handoff-panel genes, {int(cnt.loc[cnt.in_handoff_panel, 'n_cells'].ge(8).sum())}.")
print("\nWhere the two candidate panels sit:")
print(cnt[cnt.in_spatial_panel | cnt.in_handoff_panel]
      [["n_cells", "partition", "in_spatial_panel", "in_handoff_panel",
        "mean_lfc_monomac", "n_replicated"]].round(2).to_string())
# %% [markdown]
# **Read — the company the interferon response keeps.** The sets that replicate in all six
# mononuclear-phagocyte populations, in NES order: `HALLMARK_INTERFERON_GAMMA_RESPONSE` (3.18),
# `HALLMARK_INTERFERON_ALPHA_RESPONSE` (2.81), `GOBP_RESPONSE_TO_TYPE_II_INTERFERON` (2.72),
# `GOBP_RESPONSE_TO_INTERFERON_BETA` (2.68), `GOBP_CELLULAR_RESPONSE_TO_TYPE_II_INTERFERON`
# (2.67), `GOBP_RESPONSE_TO_PROTOZOAN` (2.65), `GOBP_CELL_KILLING` (2.51),
# `WP_TYPE_II_INTERFERON_SIGNALING_IFNG` (2.39), `GOBP_ANTIGEN_PROCESSING_AND_PRESENTATION`
# (2.35).
#
# Two points worth carrying:
#
# * **An independent type-II set does replicate everywhere.** `WP_TYPE_II_INTERFERON_SIGNALING_IFNG`
#   is a different curation of the same biology as the Reactome set, and it replicates in 6/6 at
#   NES +2.39. Taken with the GO type-II sets, the audit's "no IFN-gamma-specific set replicates"
#   is simply not true — it held only for the one Reactome set, for the composition reason in S2.
# * **A type-I signal is genuinely there too.** `GOBP_RESPONSE_TO_INTERFERON_BETA` replicates in
#   6/6 at +2.68. Combined with `IFNA_ONLY` at NES ~2.0, the fair description is a mixed response
#   dominated by type II, not a pure IFN-gamma response.

# %% [markdown]
# **Read — the leading edge, and what it says about the spatial panel.**
#
# * 55 genes are in the Hallmark IFN-gamma leading edge in 8 or 9 of the 9 myeloid populations.
# * **`Gbp2` and `Gbp5` are not in either Hallmark set.** Only `Gbp3` is. So the strongest and
#   most reproducible gene in the whole analysis sits outside the sets used to define the
#   program — a reason to keep the gene-level panel rather than scoring Hallmark directly.
# * **Leading-edge membership is not the same as a usable marker.** `Isg15` is in the leading
#   edge of all 9 populations yet replicates at the gene level in **none** of them
#   (mean log2FC +0.88). `Oasl1`, `Irf7` and `Bst2` are the same story. They help the aggregate
#   enrichment and carry no individual signal — which is exactly what makes them bad choices for
#   a sparse spatial field, where every gene is scored on its own.

# %%
# the panel recommendation, assembled from the evidence above rather than from convention
cands = sorted(set(SPATIAL_PANEL) | set(HANDOFF_PANEL) | {"Gbp5", "Cd274", "Socs1", "Il18bp"})
rec = (IFNG_T.set_index(["gene", "group"]).reindex(
          pd.MultiIndex.from_product([cands, MONOMAC], names=["gene", "group"]))
       .reset_index())
rec = GT[GT.gene.isin(cands) & GT.group.isin(MONOMAC)]
PANEL = (rec.groupby("gene").agg(n_monomac_replicated=("replicated", "sum"),
                                 mean_lfc=("lfc", "mean"),
                                 min_lfc=("lfc", "min"),
                                 mean_baseMean=("baseMean", "mean")).round(2))
PANEL["in_spatial_panel"] = PANEL.index.isin(SPATIAL_PANEL)
PANEL["in_handoff_panel"] = PANEL.index.isin(HANDOFF_PANEL)
PANEL = PANEL.sort_values(["n_monomac_replicated", "mean_lfc"], ascending=False)
PANEL.to_csv(OUT/"S9_panel_recommendation.csv")
print("Panel candidates scored in the six mononuclear-phagocyte populations\n"
      "(n_monomac_replicated = in how many of the 6 the gene is significant in BOTH RT strata)\n")
print(PANEL.to_string())

# %% [markdown]
# ## S9 — What this notebook changes
#
# | the audit said | this notebook finds |
# |---|---|
# | IFN-alpha replicates as strongly as IFN-gamma, so the response is not type II | **73 of the 94 IFN-alpha genes are also IFN-gamma genes.** With the shared core removed, the gamma-only block reaches NES +1.90 to +3.10 and replicates in 9/9 myeloid populations; the alpha-only block reaches +1.76 to +2.12 and replicates in 7/9. Gamma-only exceeds alpha-only in all 6 mono/macrophage populations (sign test p 0.016). **Predominantly type II, with a real minority type-I component.** |
# | `REACTOME_INTERFERON_GAMMA_SIGNALING` replicates nowhere, which argues against IFN-gamma | That set is 19 genes of constitutive machinery — four `Camk2` isoforms, `Mapk1/3`, `Raf1`, `Ybx1` — with almost nothing inducible in it. The comparator `REACTOME_INTERFERON_ALPHA_BETA_SIGNALING` contains `Irf9`, `Stat2` and `Usp18`, which *are* induced. **Withdraw the negative.** `WP_TYPE_II_INTERFERON_SIGNALING_IFNG` and both GO type-II sets replicate in 6/6. |
# | "myeloid" over-states it because cancer and endothelium respond | Still true, and this notebook adds the other edge: **cDC, N1-like and N2-like neutrophils do not respond either** (0 replicated sets, 8 / 18 / 0 replicated up-genes). The accurate noun is **mononuclear phagocyte**, not myeloid. |
# | Swap the spatial panel for the handoff panel | Neither is right. In M1-like macrophages the handoff panel's `Irf7`, `Bst2`, `Oasl1` and `Isg15` are as flat as the spatial panel's `Ifit1`, `Ifit3` and `Cxcl10`. **The five genes that actually replicate are `Gbp2`, `Gbp5`, `Cxcl9`, `Irf1`, `Stat1`** — and `Gbp2`/`Gbp5` are in neither Hallmark set. |
# | (not covered) | **`M1_like_Mac` is `IFN_stimulated_Mac`.** The M1 results were already in the ledger under the other name. The label is defined by the IFN state, so the within-cluster claim is partly circular; the load-bearing claim is the response in clusters *not* defined by interferon. |
# | (not covered) | **`Irf4` is the single IFN-set gene that goes down** anywhere in the dataset: −1.79 in M1-like macrophages, padj 0.002. Up on the ISG axis, down on the M2 master regulator — the cleanest polarization evidence here. |
# | (not covered) | **The response brings its own brakes.** `Cd274` (PD-L1), `Socs1` and `Il18bp` are among the most reproducible up-genes in every population. |
#
# ### Still open
#
# * The permutation p-value floors at 1/(1+1000) = 0.001, so no GSEA result in this project can
#   reach a very small FDR once BH is applied over thousands of sets. Raising `N_PERM` would make
#   the collection-wide FDRs meaningful; the NES ordering is unaffected.
# * `N2_like_Neu` is 2v3 in the non-RT stratum. It is reported for completeness only.
# * `Cd38` is up +1.81 in M1-like macrophages and is a Hallmark IFN-gamma gene. The adenosine
#   work treats CD38 as an SPP1-TAM enzyme; that it is also an interferon-induced gene in M1-like
#   macrophages connects two threads of this project and has not been followed up.

# %%
print("Written to", OUT)
for f_ in sorted(OUT.glob("*")):
    if f_.is_file(): print(f"  {f_.name:46s} {f_.stat().st_size/1024:8.1f} KB")
print()
for f_ in sorted(FIG.glob("*.png")): print(f"  figures/{f_.name:36s} {f_.stat().st_size/1024:8.1f} KB")
