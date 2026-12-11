# %% [markdown]
# # 03 - Receptors: what can be trusted, who receives each family, and where they sit
#
# **Chemokine families (axes).** Defined by the receptor, with its mouse agonists. Mouse is not human
# here, and the standard human-derived databases get three of these wrong:
#
# | axis | ligands | receptor | note |
# |---|---|---|---|
# | CXCR3 | Cxcl9, Cxcl10 | Cxcr3 | Cxcl11 not in the gene list |
# | CCR5 | Ccl3, Ccl4, Ccl5 | Ccr5 | |
# | CCR2 | Ccl2, Ccl7, Ccl12 | Ccr2 | Ccl12 = MCP-5, signals through CCR2 and not CCR1/3/5 (Sarafi 1997). **Ccl8 is left out**: mouse CCL8 is a CCR8 agonist and does not activate CCR2 (Islam 2011), unlike human CCL8 |
# | CCR1 | Ccl3, Ccl5, Ccl6, Ccl7, Ccl9 | Ccr1 | Ccl6 and Ccl9 are rodent-only CCR1 ligands |
# | CXCR4 | Cxcl12 | Cxcr4 | Ackr3 binds it too but scavenges |
# | CXCR6 | Cxcl16 | Cxcr6 | sparse receptor |
# | CXCR2 | Cxcl1, Cxcl2, Cxcl3, Cxcl5, Ppbp | Cxcr2 | sparse receptor |
# | CCR7 | Ccl19, Ccl21a | Ccr7 | sparse receptor |
#
# **Who receives.** Where the receptor transcript is detected well (Ccr5, Ccr2, Ccr1, Cxcr4) the
# receivers are the receptor-positive cells. Where it is too sparse, the receivers are the cells known
# to carry it, called from several lineage transcripts: T cells for CXCR3 and CXCR6, neutrophils for CXCR2.
#
# **Depth control, everywhere.** `gene > 0` is a detection call and deeply sequenced cells detect
# everything. Every receiver cell is therefore paired with control cells from the same section with the
# same total UMI and no receptor. All enrichments below are receiver / control.
#
# Outputs: `receptors/receivers.parquet`, `receptor_validity.csv`, `receiver_zone_enrichment.csv`,
# `receiver_distance_profile.csv`, `axes.json`.

# %%
import warnings; warnings.filterwarnings("ignore")
import itertools, json
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

PROJ = Path("/Users/janzules/Roselab/Spatial/CAR_T")
OUT = PROJ/"results/chemokine_communication"; CACHE, HZ, REC, STATE = OUT/"cache", OUT/"hotzones", OUT/"receptors", OUT/"_state"
SC = PROJ/"data/sc-reference/annotation_v4.h5ad"
N_CTRL, N_DEPTH_BINS, SEED = 5, 40, 0

AXES = {   # ligands, receptor, receiver population, measurable at cell level?
    "CXCR3": dict(ligands=["Cxcl9", "Cxcl10"], receptor="Cxcr3", receivers="T cells", tier="carrier"),
    "CCR5":  dict(ligands=["Ccl3", "Ccl4", "Ccl5"], receptor="Ccr5", receivers="Ccr5+ cells", tier="transcript"),
    "CCR2":  dict(ligands=["Ccl2", "Ccl7", "Ccl12"], receptor="Ccr2", receivers="Ccr2+ cells", tier="transcript"),
    "CCR1":  dict(ligands=["Ccl3", "Ccl5", "Ccl6", "Ccl7", "Ccl9"], receptor="Ccr1", receivers="Ccr1+ cells", tier="transcript"),
    "CXCR4": dict(ligands=["Cxcl12"], receptor="Cxcr4", receivers="Cxcr4+ cells", tier="transcript"),
    "CXCR6": dict(ligands=["Cxcl16"], receptor="Cxcr6", receivers="T cells", tier="carrier"),
    "CXCR2": dict(ligands=["Cxcl1", "Cxcl2", "Cxcl3", "Cxcl5", "Ppbp"], receptor="Cxcr2", receivers="neutrophils", tier="carrier"),
    "CCR7":  dict(ligands=["Ccl19", "Ccl21a"], receptor="Ccr7", receivers="Ccr7+ cells", tier="sparse"),
}
json.dump(AXES, open(REC/"axes.json", "w"), indent=1)

cells = pd.read_parquet(CACHE/"cells.parquet"); Z = pd.read_parquet(HZ/"zones.parquet")
P = sp.load_npz(CACHE/"panel_counts.npz").tocsc(); genes = pd.read_csv(CACHE/"panel_genes.csv").gene.tolist(); J = {g: i for i, g in enumerate(genes)}
D = pd.read_csv(CACHE/"design.csv", dtype={"tumor_loc": str}).set_index("tissue")
cnt = lambda gl: np.asarray(P[:, [J[g] for g in gl]].sum(1)).ravel()
pos = lambda g: np.asarray(P[:, J[g]].todense()).ravel() > 0
U = cells.total_umi.to_numpy(); by_tissue = cells.groupby("tissue").indices

# %% [markdown]
# ## 1. Does each receptor sit in the cells that should carry it?
#
# Lineage transcripts inside receptor-positive cells, against depth-matched receptor-negative cells.
# `Cd3e` and `S100a8` are the benchmarks: what a real T-cell or neutrophil marker looks like here.

# %%
LINEAGE = {"T cell": ["Cd3d", "Cd3e", "Cd3g", "Trac", "Trbc2"], "CD8": ["Cd8a", "Cd8b1"], "NK": ["Klrb1c", "Klrk1", "Nkg7", "Prf1", "Gzma"],
           "Mono/mac": ["C1qa", "Csf1r", "Adgre1", "Itgam", "Cd68"], "Neutrophil": ["S100a8", "S100a9", "Retnlg", "Csf3r"],
           "DC": ["Flt3", "Itgax", "Fscn1", "Clec9a", "Cd209a"], "Fibro/endo": ["Col1a1", "Col3a1", "Pecam1", "Cdh5"], "Tumor": ["Epcam", "Krt8", "Krt18"]}
L = np.column_stack([cnt(v) for v in LINEAGE.values()]); rng = np.random.default_rng(SEED)
qbin = {t: pd.qcut(pd.Series(U[ix]).rank(method="first"), N_DEPTH_BINS, labels=False).to_numpy() for t, ix in by_tissue.items()}

def matched(mask, n_ctrl=N_CTRL):
    """For every True cell, n_ctrl False cells of the same section and depth bin. Returns row indices (with repeats)."""
    out = []
    for t, ix in by_tissue.items():
        m, q = mask[ix], qbin[t]
        for b in np.unique(q[m]):
            pool = np.flatnonzero((q == b) & ~m)
            if len(pool): out.append(ix[rng.choice(pool, n_ctrl * int((m & (q == b)).sum()))])
    return np.concatenate(out) if out else np.array([], int)

rows = []
for g in ["Cxcr3", "Cxcr6", "Ccr5", "Ccr2", "Ccr1", "Cxcr4", "Ccr7", "Cxcr2", "Ackr3", "Ccr8", "Ccr4", "Ccrl2", "Cmklr1", "Cd3e", "S100a8"]:
    m = pos(g); c = matched(m)
    drop = np.column_stack([cnt([g]) if g in v else np.zeros(len(U)) for v in LINEAGE.values()])     # never count the gene against itself
    a = (L[m] - drop[m]).sum(0) / U[m].sum(); b = (L[c] - drop[c]).sum(0) / U[c].sum()
    rows.append(dict(gene=g, n_positive=int(m.sum()), detect_pct=100 * m.mean(), **dict(zip(LINEAGE, a / b))))
V = pd.DataFrame(rows).set_index("gene"); V.to_csv(REC/"receptor_validity.csv")
print("fold enrichment of lineage transcripts in receptor+ cells vs depth-matched receptor- cells:"); print(V.round(2).to_string())

# %% [markdown]
# Receptor-positive fraction in single cell, the reference for who carries what.

# %%
import anndata as ad
a = ad.read_h5ad(SC, backed="r"); rec = ["Cxcr3", "Cxcr6", "Ccr5", "Ccr2", "Ccr1", "Cxcr4", "Ccr7", "Cxcr2", "Ackr3", "Ccr8", "Ccr4", "Cx3cr1", "Xcr1"]
X = a[:, rec].layers["counts"][:]; X = X.toarray() if sp.issparse(X) else np.asarray(X); keep = (a.obs.condition != "NoTx").to_numpy()
SCR = pd.DataFrame(100 * (X[keep] > 0), columns=rec).groupby(a.obs.cell_type_lvl2.astype(str).to_numpy()[keep]).mean(); SCR["n_cells"] = a.obs.cell_type_lvl2[keep].value_counts()
SCR.to_csv(REC/"singlecell_receptor_pct.csv"); print("\nsingle cell, % of cells with the receptor (treated):"); print(SCR.round(0).astype(int).to_string())

# %% [markdown]
# ## 2. Receiver populations
#
# T cell = any of `Cd3d Cd3e Cd3g Trac Trbc2 Cd8a Cd8b1`. `Trbc1` is excluded: it is detected ten times
# more often and does not co-occur with the other T-cell genes, so here it is background.
# NK = `Ncr1`. Neutrophil = `S100a8` with `S100a9`, or `Retnlg`, or `Cxcr2`.

# %%
POP = {"T cells": cnt(["Cd3d", "Cd3e", "Cd3g", "Trac", "Trbc2", "Cd8a", "Cd8b1"]) > 0, "NK cells": pos("Ncr1"),
       "neutrophils": (pos("S100a8") & pos("S100a9")) | pos("Retnlg") | pos("Cxcr2"),
       **{f"{g}+ cells": pos(g) for g in ["Ccr5", "Ccr2", "Ccr1", "Cxcr4", "Ccr7", "Cxcr3", "Cxcr6", "Ackr3"]},
       "tumor cells (Krt8/18)": cnt(["Krt8", "Krt18"]) > 1}
RV = pd.DataFrame({"tissue": cells.tissue.values, **POP}); RV.to_parquet(REC/"receivers.parquet", index=False)
cens = RV.groupby("tissue").sum().join(D[["condition", "tumor_loc"]]); print("\nreceivers per section, median by arm:"); print(cens.groupby(["tumor_loc", "condition"]).median().astype(int).to_string())

# %% [markdown]
# ## 3. Where receivers sit relative to the IFN-gamma hot zones

# %%
EDGES = [-1, 0.1, 25, 50, 100, 150, 200, 300, 400, 600, 1e9]; LAB = ["in zone", "0-25", "25-50", "50-100", "100-150", "150-200", "200-300", "300-400", "400-600", ">600"]
dist = np.where(Z.zone.to_numpy(), 0, np.maximum(Z.dist_zone_um.to_numpy(), .2)); bins = pd.cut(dist, EDGES, labels=LAB)
er, pr = [], []
for name, m in POP.items():
    c = matched(m); inz = Z.zone.to_numpy()
    for t, ix in by_tissue.items():
        mi = ix[m[ix]]; ci = c[np.isin(c, ix)]
        if len(mi) < 20: continue
        a_, b_ = inz[mi].mean(), inz[ci].mean(); e = .5 / len(mi)
        er.append(dict(tissue=t, population=name, n=len(mi), pct_in_zone=100 * a_, pct_control_in_zone=100 * b_, log2_enrich=np.log2((a_ + e) / (b_ + e))))
        x = pd.Series(bins[mi]).value_counts(normalize=True); y = pd.Series(bins[ci]).value_counts(normalize=True)
        pr += [dict(tissue=t, population=name, bin=l, n=int((bins[mi] == l).sum()), ratio=x.get(l, 0) / y.get(l, np.nan) if y.get(l, 0) * len(ci) >= 20 else np.nan) for l in LAB]
E = pd.DataFrame(er).join(D[["condition", "tumor_loc", "animal"]], on="tissue"); E.to_csv(REC/"receiver_zone_enrichment.csv", index=False)
PRF = pd.DataFrame(pr).join(D[["condition", "tumor_loc", "animal"]], on="tissue"); PRF.to_csv(REC/"receiver_distance_profile.csv", index=False)
def signflip(v):
    v = np.asarray(v, float); S = np.array(list(itertools.product([1, -1], repeat=len(v))), np.int8); return float((np.abs(S @ v) >= abs(v.sum()) - 1e-9).mean())
E["mouse_id"] = E.condition + "_m" + E.animal.str.rsplit("_", n=1).str[1]
m = E.groupby(["population", "mouse_id"]).log2_enrich.mean().reset_index(); s = m.groupby("population").log2_enrich.agg(["mean", lambda v: int((v > 0).sum()), "size", signflip]); s.columns = ["log2_enrich", "mice_up", "n_mice", "p"]
print("\nreceivers in the hot zone vs depth-matched controls (mouse as the unit):"); print(s.sort_values("log2_enrich", ascending=False).round(4).to_string())
print("\nby arm (log2):"); print(E.groupby(["population", "tumor_loc", "condition", "animal"]).log2_enrich.mean().groupby(["population", "tumor_loc", "condition"]).mean().unstack([1, 2]).round(2).to_string())
print("\nreceiver / control ratio by distance from the hot-zone edge (treated, median of sections):")
print(PRF[PRF.condition != "NoTx"].groupby(["population", "bin"]).ratio.median().unstack().reindex(columns=LAB).round(2).to_string())
json.dump(dict(stage="03"), open(STATE/"03_done.json", "w")); print("STAGE 03 DONE")
