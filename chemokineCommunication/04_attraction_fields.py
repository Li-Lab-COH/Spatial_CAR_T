# %% [markdown]
# # 04 - Chemokine fields and the pull they exert
#
# **What is modeled.** Each chemokine-expressing cell is a point source. Secreted ligand spreads by
# diffusion and is lost at a constant rate, so at steady state a source contributes
# `K0(r / L) / (2 pi L^2)` at distance `r` (2-D diffusion with decay). `L` is the decay length. A cell
# senses the gradient as the **difference in receptor occupancy across its own length** (10 um), the
# standard chemotaxis readout:
#
#     field c(x) = sum_i s_i K(|x - x_i|)          pull(x) = 10 um * grad[ c / (c + Kd) ]
#
# * `s_i` = the cell's ligand UMIs per 10,000 total UMIs, so sequencing depth does not enter.
# * `L` = 100 um. Dendritic cells home to CCL21 from up to ~90 um in mouse skin (Weber 2013). 50 and
#   200 um are run as sensitivity checks.
# * `Kd` is not knowable in these units. It is set once per family to the median field of treated tissue
#   and held fixed across sections; a third and three times that value are also run.
#
# **What it is not.** This is the attraction that the *transcripts* predict. It is not a measurement of
# protein, gradients or migration.
#
# **What is measured.** Whether receiver cells actually sit where the field is higher than it is for
# depth-matched cells *within 100 um of them*, so broad co-location of immune-rich areas does not count.
# Sources within 15 um are removed first, which takes out self-secretion and segmentation spillover.
# Every receiver is also scored against the *wrong* families' fields. If the right pairing does no better
# than the wrong ones, the positioning is not evidence for that receptor.
#
# Outputs: `fields/section_metrics.csv`, `specificity_matrix.csv`, `kd.json`.

# %%
import warnings; warnings.filterwarnings("ignore")
import itertools, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.special import k0

PROJ = Path("/Users/janzules/Roselab/Spatial/CAR_T")
OUT = PROJ/"results/chemokine_communication"; CACHE, HZ, REC, FLD, STATE = OUT/"cache", OUT/"hotzones", OUT/"receptors", OUT/"fields", OUT/"_state"
AXES = json.load(open(REC/"axes.json")); H = 5.0                       # grid step, um
L_PRIM, R_EXCL, CELL_LEN, N_SHIFT, SEED = 100.0, 15.0, 10.0, 40, 0
RECEIVERS = ["T cells", "NK cells", "Ccr5+ cells", "Ccr2+ cells", "Ccr1+ cells", "Cxcr4+ cells", "Ccr7+ cells", "neutrophils"]

# %%
def kernel(L, r_min=0.0):
    """Steady-state diffusion-decay kernel on the grid, integral 1 over the plane. r_min zeroes the core."""
    n = int(np.ceil(6 * L / H)); g = np.arange(-n, n + 1) * H; r = np.hypot(*np.meshgrid(g, g)); a = H / np.sqrt(np.pi)
    with np.errstate(divide="ignore"): K = k0(r / L)
    K[n, n] = -np.log(a / (2 * L)) - 0.5772 + 0.5                      # mean of K0 over the central pixel
    K = K / (2 * np.pi * L**2); K[r < r_min] = 0; return K

class Section:
    """Grid, emission and field helpers for one tissue section."""
    def __init__(s, t):
        s.t = t; C = pd.read_parquet(CACHE/"cells.parquet", columns=["tissue", "x_um", "y_um", "total_umi"], filters=[("tissue", "==", t)])
        s.ix = C.index.to_numpy() if not isinstance(C.index, pd.RangeIndex) else None
        full = pd.read_parquet(CACHE/"cells.parquet", columns=["tissue"]).tissue.to_numpy(); s.ix = np.flatnonzero(full == t)
        s.xy = C[["x_um", "y_um"]].to_numpy(); s.U = C.total_umi.to_numpy(); s.o = s.xy.min(0) - 2 * H
        s.ij = np.round((s.xy - s.o) / H).astype(int)[:, ::-1]; s.shape = tuple(s.ij.max(0) + 3)       # (row = y, col = x)
        P = sp.load_npz(CACHE/"panel_counts.npz").tocsr()[s.ix].tocsc(); genes = pd.read_csv(CACHE/"panel_genes.csv").gene.tolist()
        s.zone = pd.read_parquet(HZ/"zones.parquet", columns=["zone"]).zone.to_numpy()[s.ix]
        s.rv = pd.read_parquet(REC/"receivers.parquet").iloc[s.ix].reset_index(drop=True)
        ok = s.U >= 50                                                  # cells with almost no RNA cannot give a rate
        s.em = {}
        for ax, d in AXES.items():
            c = np.asarray(P[:, [genes.index(g) for g in d["ligands"]]].sum(1)).ravel(); v = np.where(ok, 1e4 * c / np.maximum(s.U, 1), 0)
            s.em[ax] = np.minimum(v, np.quantile(v[v > 0], .995)) if (v > 0).sum() > 20 else v          # one extreme low-UMI cell must not own the map
    def grid(s, w): return np.bincount(np.ravel_multi_index(s.ij.T, s.shape), weights=w, minlength=np.prod(s.shape)).reshape(s.shape)
    def field(s, w, K): return 1e4 * fftconvolve(s.grid(w), K, mode="same")      # ligand UMI-per-10k per 100 x 100 um
    def at(s, F): return F[s.ij[:, 0], s.ij[:, 1]]

def pull(F, Kd):
    """Occupancy difference across one cell length; returns (x, y) components as a fraction of receptors."""
    gy, gx = np.gradient(F / (F + Kd), H); return gx * CELL_LEN, gy * CELL_LEN

# %% [markdown]
# ## 1. Kd per family: the median field over cells of treated sections

# %%
def med_field(a):
    t, L = a; s = Section(t); K = kernel(L); return {ax: np.quantile(s.at(s.field(s.em[ax], K)), np.linspace(.01, .99, 99)) for ax in AXES}

# %% [markdown]
# ## 2. Metrics per section

# %%
def controls(s, m, rng, radius=100.0, n=3):
    """For each receiver, up to n receptor-negative cells within `radius` in the same depth quintile."""
    q = pd.qcut(pd.Series(s.U).rank(method="first"), 5, labels=False).to_numpy(); who = np.flatnonzero(m); a, b = [], []
    if len(who) > 4000: who = rng.choice(who, 4000, replace=False)
    tr = {k: cKDTree(s.xy[(q == k) & ~m]) for k in range(5) if ((q == k) & ~m).sum() > n}; pool = {k: np.flatnonzero((q == k) & ~m) for k in range(5)}
    for k in tr:
        w = who[q[who] == k]
        for i, nb in zip(w, tr[k].query_ball_point(s.xy[w], radius)):
            if len(nb) >= n: a.append(np.full(n, i)); b.append(pool[k][rng.choice(nb, n, replace=False)])
    return (np.concatenate(a), np.concatenate(b)) if a else (np.array([], int),) * 2

def run(args):
    t, KD, L, kd_mult, full = args
    s = Section(t); rng = np.random.default_rng(SEED); K, Kx = kernel(L), kernel(L, R_EXCL); rows, spec = [], []
    ztree = cKDTree(s.xy[s.zone]); dz, jz = ztree.query(s.xy); tozone = s.xy[s.zone][jz] - s.xy; near = ~s.zone & (dz > 15) & (dz <= 300)
    pairs = {r: controls(s, s.rv[r].to_numpy(), rng) for r in RECEIVERS} if full else {}
    tree = cKDTree(s.xy); zid = pd.read_parquet(HZ/"zones.parquet", columns=["zone_id"]).zone_id.to_numpy()[s.ix]
    sizes = pd.Series(zid[s.zone & (zid >= 0)]).value_counts().to_numpy(); sizes = np.r_[sizes, np.full((s.zone.sum() - sizes.sum()) // 8, 8)]   # loose zone cells count as patches of 8
    def zone_stats(zmask, F, gx, gy, w, rec, toz, nr):
        Fz = s.field(w * zmask, K); r = rec & nr
        if r.sum() < 10: return (np.nan,) * 4
        gyz, gxz = np.gradient(Fz, H); gyt, gxt = np.gradient(F, H)
        ax_, ay_ = s.at(gxt)[r], s.at(gyt)[r]; nrm = np.maximum(ax_**2 + ay_**2, 1e-30)
        share = np.clip((s.at(gxz)[r] * ax_ + s.at(gyz)[r] * ay_) / nrm, -1, 2)                          # part of the pull that comes from zone sources
        u = toz[r] / np.maximum(np.hypot(*toz[r].T), 1e-9)[:, None]; cos = (ax_ * u[:, 0] + ay_ * u[:, 1]) / np.sqrt(nrm)
        return w[zmask].sum() / max(w.sum(), 1e-9), float((s.at(Fz)[r] / np.maximum(s.at(F)[r], 1e-9)).mean()), float(np.median(share)), float(cos.mean())
    for ax, d in AXES.items():
        w = s.em[ax]; F = s.field(w, K); kd = KD[ax] * kd_mult; px, py = pull(F, kd); mag = np.hypot(s.at(px), s.at(py)); rec = s.rv[d["receivers"]].to_numpy()
        es, cs, ps, cs_ = zone_stats(s.zone, F, px, py, w, rec, tozone, near)
        r = dict(tissue=t, axis=ax, L=L, kd_mult=kd_mult, n_receivers=int(rec.sum()), emission_share=es, conc_share=cs, pull_share=ps, cos_to_zone=cs_,
                 field_receivers=float(s.at(F)[rec].mean()) if rec.any() else np.nan, field_tissue=float(s.at(F).mean()), field_zone=float(s.at(F)[s.zone].mean()), field_outside=float(s.at(F)[~s.zone].mean()),
                 pull_receivers_pct=100 * float(mag[rec].mean()) if rec.any() else np.nan, pull_near_pct=100 * float(mag[rec & near].mean()) if (rec & near).any() else np.nan)
        Fz = s.at(s.field(w * s.zone, K)); r["influence_x_zone"] = float(((Fz > .5 * s.at(F))).sum() / s.zone.sum())       # cells whose local ligand is mostly zone-made, per zone cell
        if full:
            nul = []
            for _ in range(N_SHIFT):                                     # same number of patches with the same cell counts, centered on random cells
                zn = np.zeros(len(s.xy), bool)
                for n_, c_ in zip(sizes, rng.choice(len(s.xy), len(sizes), replace=False)): zn[tree.query(s.xy[c_], n_)[1]] = True
                d2, j2 = cKDTree(s.xy[zn]).query(s.xy); nul.append(zone_stats(zn, F, px, py, w, rec, s.xy[zn][j2] - s.xy, ~zn & (d2 > 15) & (d2 <= 300)) + (zn.mean(),))
            nul = np.array(nul, float); r["null_n"] = len(nul)
            if len(nul): r.update(null_emission_share=np.nanmean(nul[:, 0]), null_pull_share=np.nanmean(nul[:, 2]), null_cos=np.nanmean(nul[:, 3]), null_zone_frac=nul[:, 4].mean())
            Fx = s.at(s.field(w, Kx))
            for rc, (a, b) in pairs.items():                             # every receiver against every family's field
                for scope, k_ in (("all", np.ones(len(a), bool)), ("near zone", dz[a] <= 150)):
                    if k_.sum() >= 90: spec.append(dict(tissue=t, scope=scope, axis=ax, receiver=rc, n_pairs=int(k_.sum()), p_higher=float((Fx[a[k_]] > Fx[b[k_]]).mean() + .5 * (Fx[a[k_]] == Fx[b[k_]]).mean())))
        rows.append(r)
    return rows, spec

if __name__ == "__main__":
    D = pd.read_csv(CACHE/"design.csv", dtype={"tumor_loc": str}).set_index("tissue"); T = D.index.tolist(); tr = D.index[D.condition != "NoTx"].tolist(); t0 = time.time()
    with ProcessPoolExecutor(8) as ex:
        KDS = {}
        for L in (50.0, 100.0, 200.0):
            q = list(ex.map(med_field, [(t, L) for t in tr])); KDS[L] = {ax: float(np.median([x[ax][49] for x in q])) for ax in AXES}
        json.dump({str(k): v for k, v in KDS.items()}, open(FLD/"kd.json", "w"), indent=1); print("Kd (median field, treated):", {k: round(v, 2) for k, v in KDS[100.0].items()}, f"{time.time()-t0:.0f}s", flush=True)
        jobs = [(t, KDS[100.0], 100.0, 1.0, True) for t in T]
        sens = [(t, KDS[L], L, m, False) for L, m in [(50.0, 1.0), (200.0, 1.0), (100.0, 1/3), (100.0, 3.0)] for t in T]
        res = list(ex.map(run, jobs + sens))
    M = pd.DataFrame([r for a, _ in res for r in a]).join(D[["condition", "tumor_loc", "animal"]], on="tissue"); M.to_csv(FLD/"section_metrics.csv", index=False)
    S = pd.DataFrame([r for _, b in res for r in b]).join(D[["condition", "tumor_loc", "animal"]], on="tissue"); S.to_csv(FLD/"specificity_matrix.csv", index=False); print(f"all sections done {time.time()-t0:.0f}s")

# %% [markdown]
# ## 3. How much of the pull comes from the hot zones

# %%
    pd.set_option("display.width", 250); X = M[(M.L == 100) & (M.kd_mult == 1) & (M.condition != "NoTx")]
    print("\ntreated sections, median. Zones are 5% of cells; null = patches of the same cell counts at random positions in the same tissue")
    print(X.groupby("axis")[["emission_share", "null_emission_share", "conc_share", "pull_share", "null_pull_share", "cos_to_zone", "null_cos", "influence_x_zone", "pull_near_pct"]].median().reindex(AXES).round(3).to_string())
    MATCH = {"T cells": ["CXCR3", "CXCR6"], "NK cells": ["CCR5", "CCR2"], "Ccr5+ cells": ["CCR5"], "Ccr2+ cells": ["CCR2"], "Ccr1+ cells": ["CCR1"], "Cxcr4+ cells": ["CXCR4"], "Ccr7+ cells": ["CCR7"], "neutrophils": ["CXCR2"]}
    S["mouse_id"] = S.condition + "_m" + S.animal.str.rsplit("_", n=1).str[1]
    def signflip(v): v = np.asarray(v, float); Q = np.array(list(itertools.product([1, -1], repeat=len(v))), np.int8); return float((np.abs(Q @ v) >= abs(v.sum()) - 1e-9).mean())
    for scope in ("all", "near zone"):
        x = S[(S.condition != "NoTx") & (S.scope == scope)]; sm = x.groupby(["receiver", "axis"]).p_higher.median().unstack().reindex(index=RECEIVERS, columns=list(AXES))
        print(f"\n[{scope}] do receivers sit higher in the field than depth-matched cells within 100 um? (P(higher), 0.5 = no; columns = ligand family)"); print(sm.round(3).to_string())
        w = x.pivot_table(index=["mouse_id", "tissue", "receiver"], columns="axis", values="p_higher").reindex(columns=list(AXES)); w = w.sub(w.mean(axis=1), axis=0); w = w - w.groupby(["mouse_id", "tissue"]).transform("mean")    # remove receiver and family main effects
        out = [(rc, ax, d.mean(), int((d > 0).sum()), len(d), signflip(d)) for rc, axs in MATCH.items() for ax in axs if len(d := w[ax].xs(rc, level="receiver").groupby("mouse_id").mean().dropna()) >= 6]
        print("    right pairing beyond what that receiver does with every family and that family with every receiver:"); print(pd.DataFrame(out, columns=["receiver", "family", "excess P", "mice_up", "n_mice", "p"]).round(4).to_string(index=False))
    print("\nsensitivity, median over treated sections:"); print(M[M.condition != "NoTx"].groupby(["axis", "L", "kd_mult"])[["emission_share", "pull_share", "cos_to_zone"]].median().unstack([1, 2]).round(2).to_string())
    json.dump(dict(stage="04"), open(STATE/"04_done.json", "w")); print("STAGE 04 DONE")
