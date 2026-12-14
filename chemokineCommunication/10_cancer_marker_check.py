# # 10 - Is keratin the right cancer-cell marker, and does the RT + PSCA nest result need it?
#
# Single cell (`annotation_v4`): is `Cancer_cell` malignant by evidence that uses no marker (Y-chromosome RNA),
# how good are Krt8 / Krt18, and which genes do better? Panel rule, fixed on single cell only: > 1 UMI per 10k in
# cancer cells, detected in >= 20% of them and <= 15% of every other type, >= 8x the next-highest type, >= 4x the
# rest of the sample in >= 28 of 29 samples. Hemoglobins (ambient) and keratins are left out.
# Spatial: nests redrawn with that panel at the same share of cells as the keratin nests, then stage 06 section 5b rerun.
# The panel comes from this project's own data; it is not a published set. Outputs: `cancer_markers/`.
import warnings; warnings.filterwarnings("ignore")
import itertools, json
from pathlib import Path
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp, zarr
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 40)
PROJ = Path("/Users/janzules/Roselab/Spatial/CAR_T"); OUT = PROJ/"results/chemokine_communication"; CACHE = OUT/"cache"; MK = OUT/"cancer_markers"; MK.mkdir(exist_ok=True)
YG = ["Ddx3y", "Eif2s3y", "Uty", "Kdm5d"]; KER = ["Krt8", "Krt18"]

# ## 1. Single cell
a = ad.read_h5ad(PROJ/"data/sc-reference/annotation_v4.h5ad", backed="r"); C = a.layers["counts"][:].tocsr(); g = np.array(a.var_names); gi = {x: i for i, x in enumerate(g)}
lab = a.obs.cell_type_lvl2.astype(str).to_numpy(); can = lab == "Cancer_cell"; samp = a.obs.file_name.astype(str).to_numpy(); Us = np.asarray(C.sum(1)).ravel()
types = [t for t in np.unique(lab) if (lab == t).sum() > 200]; oth = [t for t in types if t != "Cancer_cell"]; sm = lambda m: np.asarray(C[m].sum(0)).ravel()
R = pd.DataFrame({t: sm(lab == t) for t in types}, index=g); R = 1e4 * R / R.sum(); det = pd.DataFrame({t: 100 * np.asarray((C[lab == t] > 0).mean(0)).ravel() for t in types}, index=g)
T = pd.DataFrame(dict(rate=R.Cancer_cell, det=det.Cancer_cell, next_type=R[oth].idxmax(1), next_rate=R[oth].max(1), next_det=det[oth].max(1))); T["log2fc_vs_next"] = np.log2((T.rate + .02) / (T.next_rate + .02)); n4 = np.zeros(len(g), int)
per = {}
for s in np.unique(samp):
    x, y = sm((samp == s) & can), sm((samp == s) & ~can); per[s] = 1e4 * x / x.sum(); n4 += (x / x.sum()) > 4 * y / y.sum()
T["samples_4x"] = n4; T.to_csv(MK/"sc_marker_table.csv")
ok = (T.rate > 1) & (T.det >= 20) & (T.next_det <= 15) & (T.log2fc_vs_next >= 3) & (T.samples_4x >= 28) & ~T.index.str.match(r"^Hb[ab]-") & ~T.index.str.match(r"^Krt\d")
PANEL = T[ok].sort_values("log2fc_vs_next", ascending=False).index.tolist(); print("panel", PANEL); print(T.loc[PANEL + KER].round(2).to_string())
for nm, gl in {"Krt8": ["Krt8"], "Krt8 + Krt18": KER, "panel": PANEL}.items():
    n = np.asarray(C[:, [gi[x] for x in gl]].sum(1)).ravel(); print(f"{nm:13s}", " ".join(f">={c}: cancer {100*(n[can]>=c).mean():.1f}% other {100*(n[~can]>=c).mean():.1f}%;" for c in (1, 2, 3)))
PS = pd.DataFrame(per, index=g).T; PS["arm"] = [s.rsplit("_", 1)[0] for s in PS.index]
def perm(A, B):
    y = np.r_[A, B]; k = len(A); V = [y[list(c)].mean() - y[[i for i in range(len(y)) if i not in c]].mean() for c in itertools.combinations(range(len(y)), k)]; return np.array(V)
rows = []
for nm, gl in {**{x: [x] for x in PANEL + KER}, "Krt8 + Krt18": KER, "panel": PANEL}.items():
    v = np.log2(PS[gl].sum(axis=1) + .05); r = dict(gene=nm)
    for car in ("PSCA", "TAG72"):
        V = [perm(v[PS.arm == f"RTCy{car}_Tu{t}"].to_numpy(), v[PS.arm == f"Cy{car}_Tu{t}"].to_numpy()) for t in "12"]; W = (V[0][:, None] + V[1][None]).ravel() / 2
        r |= {f"{car}_Tu1": V[0][0], f"{car}_Tu2": V[1][0], f"{car}_p": (np.abs(W) >= abs(W[0]) - 1e-9).mean()}
    rows.append(r)
TR = pd.DataFrame(rows); TR.to_csv(MK/"sc_marker_rt_effect.csv", index=False); print("\nRT effect on each marker inside cancer cells, log2, 3 v 3:"); print(TR.round(2).to_string(index=False)); del C

# ## 2. Spatial counts
z = zarr.open_group(str(PROJ/"data/zarrFiles/1_C2l_annotations_400/tables/segmentation_counts"), mode="r"); var = np.asarray(z["var"]["_index"][:]).astype(object).astype(str); vi = {x: i for i, x in enumerate(var)}
NK = ["Ncr1", "Klrk1", "Nkg7", "Prf1", "Gzma", "Gzmb"]; TC = ["Cd3d", "Cd3e", "Cd3g", "Trac", "Trbc2", "Cd8a", "Cd8b1"]; IMM = ["Ptprc", "Lyz2", "C1qa"]; want = list(dict.fromkeys(PANEL + KER + YG + NK + TC + IMM)); L = z["layers"]["counts"]; ip = np.asarray(L["indptr"][:], dtype=np.int64); n = len(ip) - 1; B_ = []
for s in range(0, n, 150_000): e_ = min(s + 150_000, n); lo, hi = ip[s], ip[e_]; B_.append(sp.csr_matrix((np.asarray(L["data"][lo:hi]), np.asarray(L["indices"][lo:hi]), ip[s:e_+1] - lo), shape=(e_ - s, len(var)))[:, [vi[x] for x in want]])
P = np.asarray(sp.vstack(B_).todense(), dtype=np.float32); col = lambda gl: P[:, [want.index(x) for x in gl]].sum(1)
cells = pd.read_parquet(CACHE/"cells.parquet", columns=["tissue", "x_um", "y_um", "total_umi", "c2l_consolidated"]); U = cells.total_umi.to_numpy(); xy = cells[["x_um", "y_um"]].to_numpy(); IX = cells.groupby("tissue").indices
D = pd.read_csv(CACHE/"design.csv", dtype={"tumor_loc": str}).set_index("tissue"); zone = pd.read_parquet(OUT/"hotzones/zones.parquet", columns=["zone"]).zone.to_numpy().astype(bool); NB = {t: cKDTree(xy[ix]).query(xy[ix], 26, workers=-1)[1] for t, ix in IX.items()}
def field(gl, k=26):
    c = col(gl); f = np.zeros(n)
    for t, ix in IX.items(): f[ix] = 1e4 * c[ix][NB[t]].sum(1) / np.maximum(U[ix][NB[t]].sum(1), 1)
    return f
ker, pan = field(KER), field(PANEL); share = (ker >= 1).mean(); same = lambda f: [np.quantile(f, (ker < b).mean()) for b in (1, 2, 4, 7)]; cp = same(pan); print(f"\nkeratin nests: {100*share:.0f}% of cells; matching panel cuts {np.round(cp, 1)}")

# does each gene mark the same place as the others, and does Y RNA fall there?
F = {x: field([x]) for x in PANEL + ["Krt8"]}; rows = []
for x in F:
    rest = [y for y in PANEL if y != x]; fr = field(rest); r = [spearmanr(F[x][ix], fr[ix])[0] for ix in IX.values()]; rows.append(dict(gene=x, median_rho_with_rest_of_panel=np.median(r), min_rho=np.min(r)))
CO = pd.DataFrame(rows); CO.to_csv(MK/"spatial_coherence.csv", index=False); print(CO.round(2).to_string(index=False))
yc, ic = col(YG), col(["Ptprc"]); nk_, np_ = ker >= 1, pan >= cp[0]; rr = lambda c, m: 1e4 * c[m].sum() / U[m].sum(); jac = [(nk_[ix] & np_[ix]).sum() / (nk_[ix] | np_[ix]).sum() for ix in IX.values()]
print("overlap of the two nest maps, Jaccard per section: median %.2f range %.2f-%.2f; cells agreeing %.0f%%" % (np.median(jac), min(jac), max(jac), 100 * (nk_ == np_).mean()))
rows = []
for nm, m in {"nest by both": nk_ & np_, "panel only": np_ & ~nk_, "keratin only": nk_ & ~np_, "neither": ~nk_ & ~np_}.items(): rows.append(dict(region=nm, pct_cells=100 * m.mean(), Y_per10k=rr(yc, m), Ptprc_per10k=rr(ic, m), Lyz2=rr(col(["Lyz2"]), m), C1qa=rr(col(["C1qa"]), m)))
DG = pd.DataFrame(rows); DG.to_csv(MK/"nest_agreement.csv", index=False); print(DG.round(2).to_string(index=False))
ys = [(rr(yc, np.intersect1d(ix, np.flatnonzero(np_))) < rr(yc, np.intersect1d(ix, np.flatnonzero(~np_))), rr(yc, np.intersect1d(ix, np.flatnonzero(nk_))) < rr(yc, np.intersect1d(ix, np.flatnonzero(~nk_)))) for ix in IX.values()]; print("sections with less Y RNA in nests: panel %d, keratin %d, of %d" % (*np.sum(ys, 0), len(ys)))
c2 = cells.c2l_consolidated.astype(str); print("label, panel rate per 10k (own cell only):", {t: round(float(rr(col(PANEL), (c2 == t).to_numpy())), 1) for t in ["Cancer_cell", "N1_like_Neu", "N2_like_Neu", "Treg", "Fibroblast", "Classical_Mono", "M1_like_Mac", "NK", "CD8_T"]})

# ## 3. Stage 06 section 5b with the new nests
J = D[["condition", "tumor_loc", "animal"]]; lg = lambda v: np.log2(v + .02); ARMS = {"PSCA": ("RTCyPSCA", "CyPSCA"), "TAG72": ("RTCyT72", "CyT72")}
def test(v):
    q = v.groupby(["condition", "tumor_loc", "animal"]).v.mean(); r = {}
    for car, (A, B) in ARMS.items(): V = [perm(q.loc[A, s].to_numpy(), q.loc[B, s].to_numpy()) for s in "12"]; W = (V[0][:, None] + V[1][None]).ravel() / 2; r |= {f"{car}_d_Tu1": V[0][0], f"{car}_d_Tu2": V[1][0], f"{car}_d": W[0], f"{car}_p": (np.abs(W) >= abs(W[0]) - 1e-12).mean()}
    return r
def nest(gl, f, cuts):
    B = [*cuts, np.inf]; r = []
    for t, ix in IX.items():
        if D.condition[t] == "NoTx": continue
        X, u, h, k = P[ix][:, [want.index(x) for x in gl]], U[ix], zone[ix], f[ix]; hz = lg(1e4 * X[h].sum(0) / u[h].sum())
        for j in range(len(cuts)):
            m = ~h & (k >= B[j]) & (k < B[j+1])
            if u[m].sum() >= 1.5e5: r += [(t, j, x, w) for x, w in zip(gl, lg(1e4 * X[m].sum(0) / u[m].sum()) - hz)]
    r = pd.DataFrame(r, columns=["tissue", "j", "g", "v"]); r["v"] -= r.groupby(["j", "g"]).v.transform("mean"); return r.groupby(["tissue", "g"]).v.mean().groupby("tissue").mean().reset_index().join(J, on="tissue")
def raw(gl, m0):
    r = []
    for t, ix in IX.items():
        if D.condition[t] == "NoTx": continue
        m = m0[ix] & ~zone[ix]; r.append((t, lg(1e4 * P[ix][m][:, [want.index(x) for x in gl]].sum(0) / U[ix][m].sum()).mean()))
    return pd.DataFrame(r, columns=["tissue", "v"]).join(J, on="tissue")
rows = [dict(nests="keratin (stage 06)", genes="NK / cytotoxic", **test(nest(NK, ker, [1, 2, 4, 7]))), dict(nests="panel", genes="NK / cytotoxic", **test(nest(NK, pan, cp))), dict(nests="panel", genes="T cell", **test(nest(TC, pan, cp)))]
for x in NK: rows.append(dict(nests="panel", genes=x, **test(nest([x], pan, cp))))
for q in (.7, .5, .25): c0 = np.quantile(pan, 1 - q); rows.append(dict(nests=f"panel, top {int(q*100)}% of cells", genes="NK / cytotoxic", **test(nest(NK, pan, [np.quantile(pan, 1 - q * w) for w in (1, .75, .5, .25)]))))
for x in PANEL: f = field([y for y in PANEL if y != x]); rows.append(dict(nests=f"panel without {x}", genes="NK / cytotoxic", **test(nest(NK, f, same(f)))))
for x in PANEL: rows.append(dict(nests=f"{x} alone", genes="NK / cytotoxic", **test(nest(NK, F[x], same(F[x])))))
rows += [dict(nests="keratin, unmatched, absolute", genes="NK / cytotoxic", **test(raw(NK, nk_))), dict(nests="panel, unmatched, absolute", genes="NK / cytotoxic", **test(raw(NK, np_)))]
H = pd.DataFrame(rows); H.to_csv(MK/"nest_nk_retest.csv", index=False); print("\nRT effect, log2:"); print(H.round(3).to_string(index=False))
q = pd.DataFrame([(t, (ker[ix] >= 1).mean(), (pan[ix] >= cp[0]).mean(), lg(rr(col(KER), np.intersect1d(ix, np.flatnonzero(np_)))), ) for t, ix in IX.items() if D.condition[t] != "NoTx"], columns=["tissue", "kshare", "pshare", "ker_in_panel_nests"]).join(J, on="tissue")
for c in ("kshare", "pshare", "ker_in_panel_nests"): print(c, {k: round(float(v), 3) for k, v in test(q.assign(v=q[c])).items()})
# stage 06's own tissue readout: share of UMIs outside the hot zones that sit in nests, with each nest map; then where the maps disagree
for nm, m in {"keratin": nk_, "panel": np_}.items():
    x = pd.DataFrame([(t, U[ix][m[ix] & ~zone[ix]].sum() / U[ix][~zone[ix]].sum()) for t, ix in IX.items() if D.condition[t] != "NoTx"], columns=["tissue", "v"]).join(J, on="tissue"); print(f"tumor-rich share of tissue, {nm}:", {k: round(float(v), 3) for k, v in test(x).items()}, x.groupby(["condition", "tumor_loc"]).v.mean().round(2).to_dict())
SQ = pd.DataFrame([dict(tissue=t, cells=len(ix), krt_vs_panel_rho=spearmanr(ker[ix], pan[ix])[0], jaccard=j_, keratin_nest=nk_[ix].mean(), panel_nest=np_[ix].mean(), median_umi=np.median(U[ix])) for (t, ix), j_ in zip(IX.items(), jac)]).sort_values("krt_vs_panel_rho"); SQ.to_csv(MK/"section_agreement.csv", index=False); print(SQ.round(2).to_string(index=False))
low = set(SQ.tissue[SQ.krt_vs_panel_rho < .4]); v = nest(NK, pan, cp); w = v[~v.tissue.isin(low)]; print("sections dropped for poor agreement:", sorted(low))
try: print("NK / cytotoxic, panel nests, without them:", {k: round(float(x), 3) for k, x in test(w).items()})
except Exception as err: print("retest not possible:", repr(err))
json.dump(dict(panel=PANEL, cuts=[float(x) for x in cp]), open(MK/"panel.json", "w"))
