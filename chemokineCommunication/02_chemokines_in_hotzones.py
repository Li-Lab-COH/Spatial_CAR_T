# %% [markdown]
# # 02 - Which chemokines and receptors are expressed in the IFN-gamma hot zones
#
# **Measure.** For each gene and section, UMIs of the gene per 10,000 total UMIs, summed over all
# cells inside the zone and, separately, all cells outside it. Enrichment is the log2 ratio. Summing
# before dividing makes it independent of sequencing depth: a cell with 2,000 UMIs and one with 200
# both contribute an unbiased estimate, which `gene > 0` detection or a mean of log values does not.
#
# **More producing cells, or more chemokine per cell?** A hot zone is full of monocytes and
# macrophages, so every myeloid chemokine rises there even if no cell changes. The yardstick is how
# much six myeloid *identity* genes rise in the same zone (`C1qa, Csf1r, Adgre1, Itgam, Cd68, Lyz2`):
# a chemokine that rises further than those is up beyond the extra myeloid cells.
#
# *Tried and dropped:* splitting each enrichment by c2l label into composition and within-type parts.
# It failed its negative control - identity genes such as `Cd3e` and `C1qa` came out 75% "within-type"
# when they should be ~0% - because spatial labels are diluted by spillover. Do not bring it back.
#
# **Unit.** The mouse. Both tumors of a mouse are averaged for the overall test (17 mice, exact sign
# flips); treatment contrasts use exact relabeling of animals within each tumor site.

# %%
import warnings; warnings.filterwarnings("ignore")
import itertools, json
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp
from statsmodels.stats.multitest import multipletests

PROJ = Path("/Users/janzules/Roselab/Spatial/CAR_T")
OUT = PROJ/"results/chemokine_communication"; CACHE, HZ, CEN, STATE = OUT/"cache", OUT/"hotzones", OUT/"census", OUT/"_state"
ORDER = ["NoTx", "CyT72", "RTCyT72", "CyPSCA", "RTCyPSCA"]
PRETTY = {"NoTx": "NoTx", "CyT72": "TAG72", "RTCyT72": "RT+TAG72", "CyPSCA": "PSCA", "RTCyPSCA": "RT+PSCA"}
GROUP = {"Classical_Mono": "Classical mono", "M1_like_Mac": "M1-like mac", "M2_like_Mac": "M2-like mac", "Intermediate_Mac": "Other mono/mac",
         "Nonclassical_Mono": "Other mono/mac", "Macrophage": "Other mono/mac", "Monocyte": "Other mono/mac", "cDC": "DC", "pDC": "DC", "DC": "DC",
         "N1_like_Neu": "Neutrophil", "N2_like_Neu": "Neutrophil", "Neutrophil": "Neutrophil", "CD8_T": "T / NK", "CD4_T": "T / NK", "NK": "T / NK",
         "NKT": "T / NK", "Treg": "T / NK", "Tcell": "T / NK", "B": "B", "Cancer_cell": "Tumor", "Fibroblast": "Stroma", "Endothelial": "Stroma",
         "Erythrocyte": "Erythrocyte", "Unknown": "Unassigned"}

cells = pd.read_parquet(CACHE/"cells.parquet", columns=["tissue", "c2l_consolidated", "total_umi"])
Z = pd.read_parquet(HZ/"zones.parquet"); P = sp.load_npz(CACHE/"panel_counts.npz").tocsr()
G = pd.read_csv(CACHE/"panel_genes.csv"); genes = G.gene.tolist(); cls = dict(zip(G.gene, G.cls))
D = pd.read_csv(CACHE/"design.csv", dtype={"tumor_loc": str}).set_index("tissue")
# mouse id shared by the two tumors of one animal: condition + replicate (RTCyPSCA_1_5 is mouse 2)
D["mouse_id"] = D.condition + "_m" + D.animal.str.rsplit("_", n=1).str[1]
grp = cells.c2l_consolidated.map(GROUP).fillna("Unassigned").to_numpy(); types = sorted(set(grp))

# %% [markdown]
# ## 1. Enrichment per section, and the part beyond extra myeloid cells

# %%
MYELOID_ID = ["C1qa", "Csf1r", "Adgre1", "Itgam", "Cd68", "Lyz2"]      # identity yardstick, none of them in the IFN-gamma set

def census(zone):
    rows = []
    for t, ix in cells.groupby("tissue").indices.items():
        h = zone[ix]; U = cells.total_umi.to_numpy()[ix]
        ci, co = np.asarray(P[ix][h].sum(0)).ravel(), np.asarray(P[ix][~h].sum(0)).ravel(); ui, uo = U[h].sum(), U[~h].sum(); e = .5 / ui
        l = np.log2((ci / ui + e) / (co / uo + e)); ref = l[[genes.index(g) for g in MYELOID_ID]].mean()
        rows += [(t, g, cls[g], ci[j], co[j], 1e4 * ci[j] / ui, 1e4 * co[j] / uo, l[j], l[j] - ref) for j, g in enumerate(genes)]
    R = pd.DataFrame(rows, columns=["tissue", "gene", "cls", "count_in", "count_out", "rate_in", "rate_out", "log2_enrich", "log2_beyond_myeloid"])
    return R.join(D[["condition", "tumor_loc", "animal", "mouse_id"]], on="tissue")

assert not set(MYELOID_ID) & set(json.load(open(CACHE/"ifng_sets.json"))["IFNg_noChem"])
R = census(Z.zone.to_numpy()); R.to_csv(CEN/"census_by_section.csv", index=False)

# %% [markdown]
# ## 2. Overall enrichment, mouse as the unit

# %%
def signflip(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; n = len(v)
    S = np.array(list(itertools.product([1, -1], repeat=n)), dtype=np.int8) if n <= 17 else np.random.default_rng(0).choice([1, -1], (200_000, n))
    return float((np.abs(S @ v) >= abs(v.sum()) - 1e-9).mean())

A = R.groupby(["gene", "cls", "condition", "tumor_loc", "animal", "mouse_id"], as_index=False)[["log2_enrich", "log2_beyond_myeloid", "rate_in", "rate_out", "count_in"]].mean()
M = A.groupby(["gene", "cls", "mouse_id"], as_index=False)[["log2_enrich", "log2_beyond_myeloid", "count_in"]].mean()
treated = R[R.condition != "NoTx"]; enough = treated.groupby("gene").count_in.apply(lambda v: (v >= 5).mean() >= .75)   # >=5 UMIs in the zone in >=75% of treated sections
SUM = M.groupby(["gene", "cls"]).agg(log2_enrich=("log2_enrich", "mean"), log2_beyond_myeloid=("log2_beyond_myeloid", "mean"),
                                     mice_up=("log2_enrich", lambda v: int((v > 0).sum())), n_mice=("log2_enrich", "size"),
                                     p_enrich=("log2_enrich", signflip), p_beyond=("log2_beyond_myeloid", signflip)).reset_index()
SUM["measurable"] = SUM.gene.map(enough).fillna(False).astype(bool)
for c in ("ligand", "receptor"):
    m = (SUM.cls == c) & SUM.measurable; SUM.loc[m, "q_enrich"] = multipletests(SUM.p_enrich[m], method="fdr_bh")[1]; SUM.loc[m, "q_beyond"] = multipletests(SUM.p_beyond[m], method="fdr_bh")[1]
SUM = SUM.sort_values(["cls", "log2_enrich"], ascending=[True, False]); SUM.to_csv(CEN/"census_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
for c in ("ligand", "receptor"):
    s = SUM[(SUM.cls == c) & SUM.measurable]; print(f"\n{c}s measurable in the zones ({len(s)} of {(SUM.cls == c).sum()}):")
    print(s.drop(columns=["cls", "measurable", "p_enrich", "p_beyond"]).round(3).to_string(index=False))
print("\nnot measurable in the zones:", {c: SUM[(SUM.cls == c) & ~SUM.measurable].gene.tolist() for c in ("ligand", "receptor")})

# %% [markdown]
# ## 3. How much, by condition: rate inside the zone

# %%
W = A[A.gene.isin(SUM[SUM.measurable & (SUM.cls != "context")].gene)].pivot_table(index="gene", columns=["tumor_loc", "condition"], values="rate_in").reindex(columns=[(l, c) for l in "12" for c in ORDER])
print("\nUMIs per 10k inside the zone, mean over animals:"); print(W.loc[SUM[SUM.gene.isin(W.index)].gene].round(2).to_string())

# %% [markdown]
# ## 4. Who makes them: rate by label, spatial beside single cell
#
# Spatial labels are diluted by spillover (fibroblast `Cxcl12` is ~5x the tissue average here and
# ~155x in single cell), so a share-of-total table is meaningless. The *ranking* of rates still agrees
# with single cell, which is the authority on sources.

# %%
tr = cells.tissue.map(D.condition != "NoTx").to_numpy() & Z.zone.to_numpy(); U = cells.total_umi.to_numpy()
lig = SUM[(SUM.cls == "ligand") & SUM.measurable].gene.tolist(); jl = [genes.index(g) for g in lig]
base = np.asarray(P[tr][:, jl].sum(0)).ravel() / U[tr].sum()
SRC = pd.DataFrame({ty: np.asarray(P[tr & (grp == ty)][:, jl].sum(0)).ravel() / U[tr & (grp == ty)].sum() / base for ty in types}, index=lig)
SRC.to_csv(CEN/"label_rate_ratio_in_zone.csv")
print("\nrate in each label relative to all zone cells (treated sections):"); print(SRC.round(1).to_string())

# %% [markdown]
# ## 5. Antigen-specific CAR vs control CAR: what is in the zone

# %%
def nul(a, b):
    y = np.r_[a, b]; n, k = len(y), len(a); out = []
    for c in itertools.combinations(range(n), k):
        m = np.zeros(n, bool); m[list(c)] = True; out.append(y[m].mean() - y[~m].mean())
    return np.array(out)                                                # first entry = observed
def stratified(d, col, pairs):
    """mean of the per-stratum differences, exact relabeling within strata. pairs = [(cond A, cond B, site)]"""
    V = np.zeros(1)
    for a, b, s in pairs:
        v = nul(*[d[(d.condition == c) & (d.tumor_loc == s)][col].to_numpy(float) for c in (a, b)]); V = (V[:, None] + v[None, :]).ravel()
    V /= len(pairs); return V[0], float((np.abs(V) >= abs(V[0]) - 1e-12).mean())
A["log2_rate_in"] = np.log2(A.rate_in + .01); rows = []
for g, d in A[A.gene.isin(SUM[SUM.measurable & (SUM.cls != "context")].gene)].groupby("gene"):
    r = dict(gene=g, cls=cls[g])
    for nm, pr in {"Tu1": [("CyPSCA", "CyT72", "1"), ("RTCyPSCA", "RTCyT72", "1")], "Tu2": [("CyPSCA", "CyT72", "2"), ("RTCyPSCA", "RTCyT72", "2")]}.items():
        r[f"log2_{nm}"], r[f"p_{nm}"] = stratified(d, "log2_rate_in", pr)
    rows.append(r)
PS = pd.DataFrame(rows); PS["q_Tu1"] = multipletests(PS.p_Tu1, method="fdr_bh")[1]; PS["q_Tu2"] = multipletests(PS.p_Tu2, method="fdr_bh")[1]
PS = PS.sort_values("log2_Tu1", ascending=False); PS.to_csv(CEN/"psca_vs_tag72_in_zone.csv", index=False)
print("\nPSCA vs TAG72, log2 ratio of the rate inside the zone (RT strata pooled):"); print(PS.round(3).to_string(index=False))
json.dump(dict(stage="02"), open(STATE/"02_done.json", "w")); print("STAGE 02 DONE")
