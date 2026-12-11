# %% [markdown]
# # 06 - What separates RT + PSCA from PSCA alone
#
# **Contrast.** `RTCyPSCA` vs `CyPSCA`, at the irradiated tumor (Tu1, 3 vs 4 animals) and the abscopal
# tumor (Tu2, 2 vs 4). Everything is also run for TAG72 (3 vs 2 at both sites) to ask whether an effect
# belongs to RT in general or needs the PSCA CAR.
#
# **Inference.** Exact relabeling of animals within each tumor site. `RTCyPSCA_1_2` and `_1_5` are one
# mouse and are averaged first. The smallest p the design can return is 1/35 at Tu1, 1/15 at Tu2 (so
# **Tu2 alone can never reach 0.05**) and 1/525 for both sites together, which is the test quoted.
#
# **Readouts are within-section ratios** (zone vs the rest of the same section). Absolute levels differ
# between sections for technical reasons - median UMIs run from 282 to 1,911 - and a ratio cancels that.
#
# **How this stage reads.** Section 2 finds that RT makes the immune signal look more *confined* to the hot
# zones in PSCA tumors. Sections 3 and 4 show that is robust. **Section 5 shows what it is made of**, and it
# is not a change in the hot zones or in the chemokines: RT + PSCA sections hold more tumor-rich tissue, and
# that tissue has lost its NK cells (Ncr1 and the granule genes, at the same tumor density) while T-cell
# receptor genes and the chemokines there do not change. Do not quote section 2 without section 5. Genes move together, so nothing here counts significant genes as independent evidence.
#
# Outputs: `rt_effect/`.

# %%
import warnings; warnings.filterwarnings("ignore")
import itertools, json
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from statsmodels.stats.multitest import multipletests

PROJ = Path("/Users/janzules/Roselab/Spatial/CAR_T")
OUT = PROJ/"results/chemokine_communication"; CACHE, HZ, CEN, REC, FLD, MUS, RT, STATE = [OUT/x for x in ("cache", "hotzones", "census", "receptors", "fields", "muspan", "rt_effect", "_state")]
AXES = json.load(open(REC/"axes.json")); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
D = pd.read_csv(CACHE/"design.csv", dtype={"tumor_loc": str}).set_index("tissue")

# %% [markdown]
# ## 1. Tests

# %%
def nul(a, b):
    y = np.r_[a, b]; n, k = len(y), len(a); out = []
    for c in itertools.combinations(range(n), k): m = np.zeros(n, bool); m[list(c)] = True; out.append(y[m].mean() - y[~m].mean())
    return np.array(out)                                                          # first entry is the observed labeling
pv = lambda V: float((np.abs(V) >= abs(V[0]) - 1e-12).mean())
ARMS = {"PSCA": ("RTCyPSCA", "CyPSCA"), "TAG72": ("RTCyT72", "CyT72")}

def rt_test(d, col):
    """d: one row per section with condition, tumor_loc, animal, col. Returns effects and exact p for each CAR."""
    a = d.groupby(["condition", "tumor_loc", "animal"])[col].mean().dropna(); r = {}; have = set(a.index.droplevel(2))
    if not {(c, s) for c in ("RTCyPSCA", "CyPSCA", "RTCyT72", "CyT72") for s in "12"} <= have: return None      # an arm has no usable section
    for car, (A, B) in ARMS.items():
        Vs = []
        for s in "12":
            x, y = a.loc[A, s].dropna().to_numpy(), a.loc[B, s].dropna().to_numpy()
            if len(x) < 2 or len(y) < 2: return None
            v = nul(x, y); Vs.append(v); r.update({f"{car}_noRT_Tu{s}": y.mean(), f"{car}_RT_Tu{s}": x.mean(), f"{car}_d_Tu{s}": v[0], f"{car}_p_Tu{s}": pv(v)})
        V = (Vs[0][:, None] + Vs[1][None]).ravel() / 2; r.update({f"{car}_d": V[0], f"{car}_p": pv(V)})
    # CAR x RT, permuting each label in turn; both must hold for the interaction to be quoted
    for axis in ("RT", "CAR"):
        W = []
        for s in "12":
            g = {c: a.loc[c, s].dropna().to_numpy() for c in ("RTCyPSCA", "CyPSCA", "RTCyT72", "CyT72")}
            p, q = (("RTCyPSCA", "CyPSCA"), ("RTCyT72", "CyT72")) if axis == "RT" else (("RTCyPSCA", "RTCyT72"), ("CyPSCA", "CyT72")); W.append((nul(g[p[0]], g[p[1]])[:, None] - nul(g[q[0]], g[q[1]])[None]).ravel())
        rng = np.random.default_rng(0); n = 20000; V = np.r_[(W[0][0] + W[1][0]) / 2, (W[0][rng.integers(0, len(W[0]), n)] + W[1][rng.integers(0, len(W[1]), n)]) / 2]; r["CARxRT_d"] = V[0]; r[f"CARxRT_p_perm{axis}"] = pv(V)
    return r

SHOW = ["PSCA_noRT_Tu1", "PSCA_RT_Tu1", "PSCA_noRT_Tu2", "PSCA_RT_Tu2", "PSCA_d_Tu1", "PSCA_d_Tu2", "PSCA_d", "PSCA_p", "TAG72_d", "TAG72_p", "CARxRT_p_permRT", "CARxRT_p_permCAR"]

# %% [markdown]
# ## 2. Is the immune signal more confined to the hot zones?
#
# **Confinement** = log2(rate inside the hot zones / rate outside), averaged over a fixed gene list.
# The lists are fixed by biology, not by which genes moved: the four signature chemokines (stage 02),
# the T/NK effector genes, the myeloid identity genes, and tumor keratins as the opposite control.
# Splitting it into the inside and the outside rate shows which side moved.

# %%
R = pd.read_csv(CEN/"census_by_section.csv", dtype={"tumor_loc": str})
LISTS = {"signature chemokines": ["Cxcl9", "Cxcl10", "Ccl5", "Ccl4"], "myeloid-tracking chemokines": ["Ccl2", "Ccl7", "Ccl8", "Ccl12", "Ccl9", "Cxcl16"],
         "chemokine receptors": ["Ccr5", "Ccr2", "Ccr1", "Ccrl2", "Cmklr1"], "T cell genes": ["Cd3d", "Cd3e", "Cd3g", "Trac", "Trbc2", "Cd8a", "Cd8b1"],
         "NK / cytotoxic genes": ["Ncr1", "Klrk1", "Nkg7", "Prf1", "Gzma", "Gzmb"], "Ifng": ["Ifng"], "IFN-g response panel": ["Stat1", "Irf1", "Gbp2", "Gbp5"],
         "myeloid identity": ["C1qa", "Csf1r", "Adgre1", "Itgam", "Cd68", "Lyz2"], "tumor keratins": ["Krt8", "Krt18"]}
e = .02; R["inside"], R["outside"] = np.log2(R.rate_in + e), np.log2(R.rate_out + e); rows = []
for nm, gl in LISTS.items():
    x = R[R.gene.isin(gl)].groupby(["tissue", "condition", "tumor_loc", "animal"], as_index=False)[["log2_enrich", "inside", "outside"]].mean()
    for col in ("log2_enrich", "inside", "outside"): rows.append(dict(genes=nm, readout={"log2_enrich": "confinement", "inside": "rate inside", "outside": "rate outside"}[col], **rt_test(x, col)))
C = pd.DataFrame(rows); C.to_csv(RT/"confinement.csv", index=False); print("RT effect on confinement, and which side moved (log2):"); print(C[["genes", "readout", *SHOW]].round(3).to_string(index=False))

# every gene, as a map of where the effect sits; the count is compared with its own permutation null
keep = R[R.condition.isin(["CyPSCA", "RTCyPSCA"])].groupby("gene").count_in.apply(lambda v: (v >= 5).mean() >= .75); rows = []
for g, x in R[R.gene.isin(keep.index[keep])].groupby("gene"): rows.append(dict(gene=g, cls=x.cls.iloc[0], **rt_test(x, "log2_enrich")))
GN = pd.DataFrame(rows).sort_values("PSCA_p"); chem = GN.cls != "context"; GN.loc[chem, "PSCA_q_chemokine_panel"] = multipletests(GN.PSCA_p[chem], method="fdr_bh")[1]; GN.to_csv(RT/"confinement_by_gene.csv", index=False)
print("\nchemokines and receptors, RT effect on confinement in PSCA:"); print(GN[chem][["gene", "cls", *SHOW, "PSCA_q_chemokine_panel"]].round(3).head(24).to_string(index=False))

def count_null(genes, car):
    """How many genes go up under every relabeling, so correlated genes are not counted as independent evidence."""
    A, B = ARMS[car]; W = R[R.gene.isin(genes)].groupby(["condition", "tumor_loc", "animal", "gene"]).log2_enrich.mean().unstack("gene"); Vs = []
    for s in "12":
        a, b = W.loc[A, s].to_numpy(), W.loc[B, s].to_numpy(); y = np.r_[a, b]; n, k = len(y), len(a); v = []
        for c in itertools.combinations(range(n), k): m = np.zeros(n, bool); m[list(c)] = True; v.append(y[m].mean(0) - y[~m].mean(0))
        Vs.append(np.array(v))
    V = ((Vs[0][:, None] + Vs[1][None]) / 2).reshape(-1, W.shape[1]); up = (V > 0).sum(1); mean = V.mean(1); return dict(n_genes=W.shape[1], n_up=int(up[0]), p_n_up=float((up >= up[0]).mean()), mean_shift=float(mean[0]), p_mean=float((np.abs(mean) >= abs(mean[0]) - 1e-12).mean()))
chemg = GN.gene[chem].tolist(); CN = pd.DataFrame([dict(car=c, **count_null(chemg, c)) for c in ARMS]); CN.to_csv(RT/"chemokine_panel_global_test.csv", index=False); print("\nall measurable chemokines + receptors together:"); print(CN.round(4).to_string(index=False))

# %% [markdown]
# ## 3. Does it depend on how the hot zone is defined, on the cells used, or on one mouse?

# %%
cells = pd.read_parquet(CACHE/"cells.parquet", columns=["tissue", "total_umi"]); Z = pd.read_parquet(HZ/"zones.parquet"); P = sp.load_npz(CACHE/"panel_counts.npz").tocsc(); genes = pd.read_csv(CACHE/"panel_genes.csv").gene.tolist(); U = cells.total_umi.to_numpy(); IX = cells.groupby("tissue").indices
HEAD = ["signature chemokines", "NK / cytotoxic genes", "T cell genes"]; SUB = {nm: np.column_stack([np.asarray(P[:, genes.index(g)].todense()).ravel() for g in LISTS[nm]]) for nm in HEAD}
def confinement(zone, nm, use=None):
    out = []
    for t, ix in IX.items():
        if D.condition[t] == "NoTx": continue
        k = ix if use is None else ix[use[ix]]; h = zone[k]; X = SUB[nm][k]; a, b = 1e4 * X[h].sum(0) / U[k][h].sum(), 1e4 * X[~h].sum(0) / U[k][~h].sum(); out.append(dict(tissue=t, v=float(np.log2((a + e) / (b + e)).mean())))
    return pd.DataFrame(out).join(D[["condition", "tumor_loc", "animal"]], on="tissue")
VAR = {"primary (top 5%, k=25)": "zone", "top 2.5%": "zone_q025", "top 10%": "zone_q10", "top 20%": "zone_q20", "k = 10": "zone_k10", "k = 50": "zone_k50", "no depth regression": "zone_nodepthreg", "Hallmark incl. chemokines": "zone_withChem", "FDR < 0.05, k = 10 (R01 rule)": "zone_FDR_k10"}; rows = []
for nm in HEAD:
    for lab, c in VAR.items(): r = rt_test(confinement(Z[c].to_numpy(), nm), "v"); rows.append(dict(genes=nm, check=lab, d=r["PSCA_d"], p=r["PSCA_p"], d_Tu1=r["PSCA_d_Tu1"], d_Tu2=r["PSCA_d_Tu2"], tag_d=r["TAG72_d"], tag_p=r["TAG72_p"]))
    for lab, use in {"cells with >= 300 UMI only": U >= 300, "cells within 500 um of a zone only": Z.dist_zone_um.to_numpy() <= 500}.items(): r = rt_test(confinement(Z.zone.to_numpy(), nm, use), "v"); rows.append(dict(genes=nm, check=lab, d=r["PSCA_d"], p=r["PSCA_p"], d_Tu1=r["PSCA_d_Tu1"], d_Tu2=r["PSCA_d_Tu2"], tag_d=r["TAG72_d"], tag_p=r["TAG72_p"]))
    b = confinement(Z.zone.to_numpy(), nm); a = b[b.condition.isin(ARMS["PSCA"])].groupby(["condition", "tumor_loc", "animal"]).v.mean(); L = []
    for k in a.index:
        x = a.drop(k); v = [x.loc["RTCyPSCA", s].mean() - x.loc["CyPSCA", s].mean() for s in "12"]; L.append(np.mean(v))
    rows.append(dict(genes=nm, check="leave one tumor out (range)", d=min(L), p=np.nan, d_Tu1=max(L), d_Tu2=np.nan, tag_d=np.nan, tag_p=np.nan))
ROB = pd.DataFrame(rows); ROB.to_csv(RT/"robustness.csv", index=False); print("\nrobustness of the RT effect on confinement in PSCA (log2; for leave-one-out, d and d_Tu1 are the min and max):"); print(ROB.round(3).to_string(index=False))

# %% [markdown]
# ## 4. Confinement without using the IFN-gamma zones at all
#
# If the signal really is more confined, it should be visible without the hot zones. For each gene list:
# the share of its transcripts held by the most enriched 10% of neighborhoods. Counts are split in two at
# random first; one half finds the neighborhoods and the other measures them, so noise cannot look like
# concentration.

# %%
def own_focus(nm, q=.10, k=25, seed=0):
    rng = np.random.default_rng(seed); out = []; X = SUB[nm]
    for t, ix in IX.items():
        if D.condition[t] == "NoTx": continue
        a = rng.binomial(X[ix].astype(int), .5); b = X[ix] - a; nb = NB[t]; u = U[ix]; rate = a.sum(1)[nb].sum(1) / np.maximum(u[nb].sum(1), 1); h = np.argsort(np.argsort(rate + 1e-9 * rng.random(len(ix)))) >= (1 - q) * len(ix); out.append(dict(tissue=t, v=float(np.log2(((b[h].sum() + .5) / u[h].sum()) / ((b[~h].sum() + .5) / u[~h].sum())))))
    return pd.DataFrame(out).join(D[["condition", "tumor_loc", "animal"]], on="tissue")
xy = pd.read_parquet(CACHE/"cells.parquet", columns=["x_um", "y_um"]).to_numpy(); NB = {t: cKDTree(xy[ix]).query(xy[ix], 26, workers=-1)[1] for t, ix in IX.items()}
F = pd.DataFrame([dict(genes=nm, **rt_test(own_focus(nm), "v")) for nm in HEAD]); F.to_csv(RT/"focality_without_zones.csv", index=False); print("\nconcentration in each program's own top 10% of neighborhoods (log2 inside/outside, count-split):"); print(F[["genes", *SHOW]].round(3).to_string(index=False))

# %% [markdown]
# ## 5. What the confinement is made of: the tumor compartment
#
# Every cell is placed by the tumor keratins around it (`Krt8 + Krt18` UMIs per 10k over its 25 nearest
# neighbors): **tumor-rich** >= 1, otherwise **tumor-poor**. Nest depth is the distance from a tumor-rich cell
# to the nearest tumor-poor one. Three questions, each answered relative to the same section's hot zones:
# 1. is there more tumor-rich tissue, 2. is it emptier, 3. is it still emptier at the same tumor density
# and depth, i.e. do the cells penetrate less?

# %%
LISTS5 = {k: LISTS[k] for k in ["NK / cytotoxic genes", "T cell genes", "signature chemokines", "myeloid identity", "chemokine receptors"]}
for nm in LISTS5: SUB.setdefault(nm, np.column_stack([np.asarray(P[:, genes.index(g)].todense()).ravel() for g in LISTS5[nm]]))
kc = np.asarray(P[:, [genes.index("Krt8"), genes.index("Krt18")]].sum(1)).ravel(); ker = np.zeros(len(U)); depth = np.full(len(U), np.nan); z = Z.zone.to_numpy()
for t, ix in IX.items(): ker[ix] = 1e4 * kc[ix][NB[t]].sum(1) / np.maximum(U[ix][NB[t]].sum(1), 1)
RICH = ker >= 1.0
for t, ix in IX.items():
    r = RICH[ix]
    if r.sum() > 50 and (~r).sum() > 50: depth[ix[r]] = cKDTree(xy[ix][~r]).query(xy[ix][r])[0]
np.savez_compressed(RT/"tumor_compartment.npz", keratin=ker.astype(np.float32), depth=depth.astype(np.float32))
rate = lambda X, u, m: 1e4 * X[m].sum(0) / max(u[m].sum(), 1); lg = lambda v: np.log2(v + e); rows, strata = [], []; KB, DB = [1, 2, 4, 7, 1e9], [0, 25, 60, 150, 1e9]
for t, ix in IX.items():
    if D.condition[t] == "NoTx": continue
    u = U[ix]; h, r = z[ix], RICH[ix]; base = dict(tissue=t, share_tumor_rich=u[r & ~h].sum() / u[~h].sum(), median_depth_um=float(np.nanmedian(depth[ix][r & ~h])))
    for nm in LISTS5:
        X = SUB[nm][ix]; hz = lg(rate(X, u, h)); rows.append(dict(**base, genes=nm, hot_zone=hz.mean(), tumor_rich=lg(rate(X, u, r & ~h)).mean(), tumor_poor=lg(rate(X, u, ~r & ~h)).mean(), rich_vs_zone=(lg(rate(X, u, r & ~h)) - hz).mean(), poor_vs_zone=(lg(rate(X, u, ~r & ~h)) - hz).mean()))
        for kind, val, B in (("keratin", ker[ix], KB), ("depth", depth[ix], DB)):
            for j in range(4):
                m = r & ~h & (val >= B[j]) & (val < B[j+1])
                if u[m].sum() >= 1.5e5: strata.append(dict(tissue=t, genes=nm, kind=kind, stratum=j, v=(lg(rate(X, u, m)) - hz).mean(), raw=lg(rate(X, u, m)).mean()))
J = D[["condition", "tumor_loc", "animal"]]; K5 = pd.DataFrame(rows).join(J, on="tissue"); S5 = pd.DataFrame(strata).join(J, on="tissue"); K5.to_csv(RT/"compartments_by_section.csv", index=False); S5.to_csv(RT/"tumor_strata_by_section.csv", index=False); out = []
one = K5[K5.genes == "NK / cytotoxic genes"]
for col in ("share_tumor_rich", "median_depth_um"): out.append(dict(genes="(tissue)", readout=col, **rt_test(one, col)))
for nm, x in K5.groupby("genes", sort=False):
    for col in ("hot_zone", "tumor_poor", "tumor_rich", "poor_vs_zone", "rich_vs_zone"): out.append(dict(genes=nm, readout=col, **rt_test(x, col)))
    y = S5[(S5.genes == nm) & (S5.kind == "keratin")]; y = y.assign(v=y.v - y.groupby("stratum").v.transform("mean")).groupby("tissue", as_index=False).v.mean().join(J, on="tissue"); out.append(dict(genes=nm, readout="rich_vs_zone, matched on keratin", **rt_test(y, "v")))
    w = S5[(S5.genes == nm) & (S5.kind == "depth")].pivot_table(index="tissue", columns="stratum", values="raw"); x_ = np.array([12., 42., 100., 200.])
    sl = w.apply(lambda q: np.polyfit(x_[q.notna().to_numpy()] / 100, q.dropna(), 1)[0] if q.notna().sum() >= 3 else np.nan, axis=1).rename("v").reset_index().dropna().join(J, on="tissue"); tst = rt_test(sl, "v")
    if tst: out.append(dict(genes=nm, readout="fall-off per 100 um into the nest", **tst))
T5 = pd.DataFrame(out); T5.to_csv(RT/"tumor_compartment_tests.csv", index=False); print("\nRT effect by compartment (log2 unless a share or um):"); print(T5[["genes", "readout", *SHOW]].round(3).to_string(index=False))
print("\nNK / cytotoxic, log2 vs the section's own hot zones, by depth into the nest (um):"); print(S5[(S5.genes == "NK / cytotoxic genes") & (S5.kind == "depth")].groupby(["tumor_loc", "condition", "animal", "stratum"]).v.mean().groupby(["tumor_loc", "condition", "stratum"]).mean().unstack().rename(columns=dict(enumerate(["0-25", "25-60", "60-150", ">150"]))).round(2).to_string())

# the test that section 2 fails: confinement recomputed in tumor-poor tissue only (zone and outside alike)
rows = []
for nm in HEAD: r = rt_test(confinement(z, nm, ~RICH), "v"); rows.append(dict(genes=nm, tissue="tumor-poor only", d=r["PSCA_d"], p=r["PSCA_p"], tag_d=r["TAG72_d"], tag_p=r["TAG72_p"]))
CP = pd.DataFrame(rows); CP.to_csv(RT/"confinement_tumor_poor_only.csv", index=False); print("\nconfinement (section 2) without tumor-rich tissue:"); print(CP.round(3).to_string(index=False))

# %% [markdown]
# ### 5b. Which cells are missing from the nests? Gene by gene, at matched tumor density
#
# Each gene's rate in tumor-rich tissue relative to the same section's hot zones, averaged over four
# keratin strata. If T cells were missing, `Cd3/Cd8/Trac` would fall; if NK cells are, `Ncr1` falls with the
# granule genes. BH runs over all genes listed.

# %%
GG = {"NK / cytotoxic": ["Ncr1", "Klrk1", "Nkg7", "Prf1", "Gzma", "Gzmb"], "T cell": ["Cd3d", "Cd3e", "Cd3g", "Trac", "Trbc2", "Cd8a", "Cd8b1"], "chemokine": ["Cxcl9", "Cxcl10", "Ccl5", "Ccl4", "Ccl2", "Ccl7", "Cxcl16", "Xcl1"], "receptor": ["Ccr5", "Ccr2", "Ccr1"], "other": ["Ifng", "Cd274", "C1qa"]}
def by_keratin(x, cut0=1.0):
    """log2 rate in each keratin stratum minus the section's hot zones, stratum means removed, one value per section."""
    B = [cut0] + [b for b in KB[1:] if b > cut0]; r = []
    for t, ix in IX.items():
        if D.condition[t] == "NoTx": continue
        u, y, h, k = U[ix], x[ix], z[ix], ker[ix]; hz = lg(1e4 * y[h].sum() / u[h].sum())
        for j in range(len(B) - 1):
            m = ~h & (k >= B[j]) & (k < B[j+1])
            if u[m].sum() >= 1.5e5: r.append((t, j, lg(1e4 * y[m].sum() / u[m].sum()) - hz))
    r = pd.DataFrame(r, columns=["tissue", "j", "v"]); return r.assign(v=r.v - r.groupby("j").v.transform("mean")).groupby("tissue", as_index=False).v.mean().join(J, on="tissue")
col_ = lambda g: np.asarray(P[:, genes.index(g)].todense()).ravel(); rows = []
for grp_, gl in GG.items(): rows += [dict(group=grp_, gene=g, **rt_test(by_keratin(col_(g)), "v")) for g in gl]
G5 = pd.DataFrame(rows); G5["PSCA_q"] = multipletests(G5.PSCA_p, method="fdr_bh")[1]; G5.to_csv(RT/"nest_genes_matched_on_keratin.csv", index=False); print("\nRT effect in tumor-rich tissue vs own hot zones, matched on keratin, by gene:"); print(G5[["group", "gene", "PSCA_d_Tu1", "PSCA_d_Tu2", "PSCA_d", "PSCA_p", "PSCA_q", "TAG72_d", "TAG72_p", "CARxRT_p_permRT", "CARxRT_p_permCAR"]].round(3).to_string(index=False))

# do the killers drop more than other signals in the same nests? and does the result lean on the cut or on one tumor?
mean_of = lambda gl: by_keratin_multi(gl)
def by_keratin_multi(gl, cut0=1.0): return pd.concat([by_keratin(col_(g), cut0).set_index("tissue").v for g in gl], axis=1).mean(axis=1)
NKc = mean_of(GG["NK / cytotoxic"]); rows = []
for lab, gl in {"T cell genes": GG["T cell"], "signature chemokines": LISTS["signature chemokines"], "myeloid identity": LISTS["myeloid identity"]}.items(): rows.append(dict(check=f"NK / cytotoxic minus {lab}", **rt_test((NKc - mean_of(gl)).rename("v").reset_index().join(J, on="tissue"), "v")))
for c0 in (0.5, 2.0, 3.0): rows.append(dict(check=f"NK / cytotoxic, nest cut {c0}", **rt_test(by_keratin_multi(GG["NK / cytotoxic"], c0).rename("v").reset_index().join(J, on="tissue"), "v")))
a = NKc.rename("v").reset_index().join(J, on="tissue").query("condition in ['CyPSCA', 'RTCyPSCA']").groupby(["condition", "tumor_loc", "animal"]).v.mean(); L = [np.mean([a.drop(k).loc["RTCyPSCA", s_].mean() - a.drop(k).loc["CyPSCA", s_].mean() for s_ in "12"]) for k in a.index]
H5 = pd.DataFrame(rows); H5.to_csv(RT/"nest_nk_checks.csv", index=False); print(); print(H5[["check", "PSCA_d_Tu1", "PSCA_d_Tu2", "PSCA_d", "PSCA_p", "TAG72_d", "TAG72_p", "CARxRT_p_permRT", "CARxRT_p_permCAR"]].round(3).to_string(index=False)); print(f"leave one tumor out: effect stays between {max(L):+.2f} and {min(L):+.2f} log2"); json.dump(dict(loo=[float(max(L)), float(min(L))]), open(RT/"nest_nk_loo.json", "w"))

# %% [markdown]
# ### 5c. The same test with cell-type labels
#
# c2l labels are independent of these six genes but diluted by spillover (stage 02), so this is a
# direction check, not a confirmation.

# %%
lab = pd.read_parquet(CACHE/"cells.parquet", columns=["c2l_consolidated", "c2l_strict"]); rows = []
for col in lab:
    for nm, g in {"NK": ["NK"], "CD8 T": ["CD8_T"], "other T": ["CD4_T", "Treg", "NKT"], "B": ["B"], "classical monocyte": ["Classical_Mono"]}.items():
        m = lab[col].astype(str).isin(g).to_numpy(); r = []
        for t, ix in IX.items():
            if D.condition[t] == "NoTx": continue
            for j in range(4):
                k = ~z[ix] & (ker[ix] >= KB[j]) & (ker[ix] < KB[j+1])
                if k.sum() >= 300: r.append((t, j, np.log2(m[ix][k].mean() + .002) - np.log2(m[ix][z[ix]].mean() + .002)))
        r = pd.DataFrame(r, columns=["tissue", "j", "v"]); r["v"] -= r.groupby("j").v.transform("mean"); rows.append(dict(label_set=col, label=nm, **rt_test(r.groupby("tissue", as_index=False).v.mean().join(J, on="tissue"), "v")))
LB = pd.DataFrame(rows); LB.to_csv(RT/"nest_labels_matched_on_keratin.csv", index=False); print("\nlabels, tumor-rich tissue vs own hot zones, matched on keratin:"); print(LB[["label_set", "label", "PSCA_d_Tu1", "PSCA_d_Tu2", "PSCA_d", "PSCA_p", "TAG72_d", "TAG72_p"]].round(3).to_string(index=False))

# %% [markdown]
# ## 6. Receivers, fields and MuSpAn proximity

# %%
rows = []; E = pd.read_csv(REC/"receiver_zone_enrichment.csv", dtype={"tumor_loc": str})
for pn, x in E.groupby("population"): rows.append(dict(source="receivers in hot zone (log2 vs depth-matched)", item=pn, **(rt_test(x, "log2_enrich") or {})))
M = pd.read_csv(FLD/"section_metrics.csv", dtype={"tumor_loc": str}); M = M[(M.L == 100) & (M.kd_mult == 1)].copy(); M["zone_contrast"] = np.log2(M.field_zone / M.field_outside)
for ax in AXES:
    x = M[M.axis == ax]
    for col, lab in {"emission_share": "share of ligand made in hot zones", "pull_share": "share of the pull made by hot zones", "zone_contrast": "field, hot zone vs outside (log2)", "cos_to_zone": "pull points at hot zones"}.items(): rows.append(dict(source=lab, item=ax, **(rt_test(x, col) or {})))
f = MUS/"cross_pcf.csv"
if f.exists():
    Q = pd.read_csv(f, dtype={"tumor_loc": str}); Q = Q[Q.r_um < 100].groupby(["axis", "tissue", "condition", "tumor_loc", "animal"], as_index=False)[["g", "g_control"]].mean(); Q["v"] = np.log2(Q.g / Q.g_control)
    for ax, x in Q.groupby("axis"): rows.append(dict(source="MuSpAn: receivers within 100 um of ligand sources (log2 vs matched)", item=ax, **(rt_test(x, "v") or {})))
T = pd.DataFrame(rows).dropna(subset=["PSCA_p"]); T["PSCA_q_within_source"] = T.groupby("source").PSCA_p.transform(lambda v: multipletests(v, method="fdr_bh")[1]); T.to_csv(RT/"receivers_fields_proximity.csv", index=False)
print("\nreceivers, fields, proximity:"); print(T[["source", "item", *SHOW[:10], "PSCA_q_within_source"]].sort_values(["source", "PSCA_p"]).round(3).to_string(index=False))

# %% [markdown]
# ### 6b. Is the proximity result just tumor versus stroma?
#
# Receivers and ligand sources are both scarce in tumor nests, which alone would put them near each other.
# The control cells are therefore also matched on the keratin level around them. All cells are used here
# (no subsampling), counting sources within 100 um.

# %%
RV = pd.read_parquet(REC/"receivers.parquet"); rng = np.random.default_rng(0); rows = []
def proximity(ax, match_keratin, R_=100.):
    d = AXES[ax]; L_ = np.asarray(P[:, [genes.index(g) for g in d["ligands"]]].sum(1)).ravel() > 0; r = RV[d["receivers"]].to_numpy(); out = []
    for t, ix in IX.items():
        if D.condition[t] == "NoTx": continue
        key = pd.qcut(pd.Series(U[ix]).rank(method="first"), 30, labels=False).to_numpy() * 10 + (np.digitize(ker[ix], [.5, 1, 2, 4, 7]) if match_keratin else 0); rr, s_ = np.flatnonzero(r[ix]), np.flatnonzero(L_[ix])
        if len(rr) < 60 or len(s_) < 60: continue
        ct = [rng.choice(pool, 3 * n) for b, n in zip(*np.unique(key[rr], return_counts=True)) if len(pool := np.flatnonzero((key == b) & ~r[ix]))]; tr = cKDTree(xy[ix][s_])
        f = lambda i: (tr.query_ball_point(xy[ix][i], R_, return_length=True) - tr.query_ball_point(xy[ix][i], 3., return_length=True)).mean()      # 3 um: never count the cell itself
        out.append(dict(tissue=t, v=float(np.log2(f(rr) / f(np.concatenate(ct))))))
    return pd.DataFrame(out).join(J, on="tissue")
for ax in AXES:
    for mk_ in (False, True):
        x = proximity(ax, mk_); a = x.groupby(["condition", "tumor_loc", "animal"]).v.mean(); r = rt_test(x, "v") or {}; rows.append(dict(axis=ax, matched_on="depth + keratin" if mk_ else "depth", ratio=2**a.mean(), tumors_up=int((a > 0).sum()), n_tumors=len(a), RT_in_PSCA=r.get("PSCA_d"), p=r.get("PSCA_p"), RT_in_TAG72=r.get("TAG72_d"), p_TAG72=r.get("TAG72_p")))
PX_ = pd.DataFrame(rows); PX_.to_csv(RT/"proximity_tumor_control.csv", index=False); print("\nligand sources within 100 um of receivers vs matched cells:"); print(PX_.round(3).to_string(index=False))
json.dump(dict(stage="06"), open(STATE/"06_done.json", "w")); print("STAGE 06 DONE")
