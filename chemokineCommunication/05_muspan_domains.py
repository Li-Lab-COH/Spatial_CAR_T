# %% [markdown]
# # 05 - MuSpAn domains: one per chemokine family per section
#
# Each domain holds, in microns:
#
# | collection | objects |
# |---|---|
# | `Sources` | cells with the family's ligand transcripts |
# | `Receivers` | cells that receive it (stage 03) |
# | `Control cells` | receptor-negative cells matched to the receivers on total UMI |
# | `Tissue` | the tissue outline, tears and holes cut out |
# | `IFNg hot zones` | stage 01 hot zones as shapes |
#
# with labels `role`, `cell_type`, `in_hot_zone`, `ligand_per_10k`, `ifng_gi_z`, `dist_to_zone_um`.
# The domains are saved (`muspan/domains/<FAMILY>/<SECTION>.muspan`); open one with
# `ms.io.load_domain(path_to_domain=...)`.
#
# **Two measurements per domain**
# * **Cross-PCF**, sources -> receivers, against sources -> control cells. g(r) is the density of
#   receivers at distance r from a source relative to the tissue average. The *ratio* to the control curve
#   is what is read: it removes tissue shape, cell density and sequencing depth in one step.
# * **Topographical correlation map (TCM)**, receivers around sources, minus the same map for control
#   cells. It shows *where* in the section receivers gather around their ligand.
#
# **MuSpAn 1.2.5 has a bug in the TCM.** `topographical_correlation_map` computes the circle areas, then hands
# the boundary correction an array of ones instead. Every source further than one radius from the tissue
# edge gets an area of 1 um^2, so its mark hits the ceiling as soon as one receiver is nearby and the map
# shows presence / absence, not density. `fix_tcm_area` corrects that argument in memory (the installed
# package is untouched) and `check_tcm_fix` compares the result with a direct count on every run. The
# cross-PCF does not have this problem.
#
# **Other gotchas.** (1) The default boundary is the bounding rectangle, which counts bare glass as
# tissue and inflates g(r) by ~0.2 here, so `include_boundaries` is always the tissue outline. (2) The TCM
# crashes unless `2 * kernel_radius / mesh_step` is even.

# %%
import warnings; warnings.filterwarnings("ignore")
import contextlib, io, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import scipy.sparse as sp
import muspan as ms

PROJ = Path("/Users/janzules/Roselab/Spatial/CAR_T")
OUT = PROJ/"results/chemokine_communication"; CACHE, HZ, REC, MUS, STATE = OUT/"cache", OUT/"hotzones", OUT/"receptors", OUT/"muspan", OUT/"_state"
AXES = json.load(open(REC/"axes.json"))
N_SRC, N_RCV, MAX_R, STEP, SEED = 2500, 5000, 200, 20, 0             # caps keep every domain to a few thousand points
TCM_KW = dict(radius_of_interest=100, kernel_radius=150, kernel_sigma=50, mesh_step=10)     # 100 um = one decay length; at 50 um a circle holds ~1.6 T cells and the map saturates
xy_of = lambda ring: np.asarray(ring.coords)[:-1]

def fix_tcm_area():
    mod = sys.modules["muspan.spatial_statistics.topographical_correlation_map"]
    if getattr(mod, "_area_fixed", False): return
    orig = mod.update_circle_areas_using_boundaries
    mod.update_circle_areas_using_boundaries = lambda p, areas, dist, radius, *a: orig(p, np.full(len(p), np.pi * radius**2), dist, radius, *a); mod._area_fixed = True
fix_tcm_area()

def check_tcm_fix():
    """Uniform random points must give a map near 0, and 3x denser receivers in one half must give (3x/1.5x of average)."""
    r = np.random.default_rng(1); d = ms.domain("check"); side = 2000.; d.add_points(r.uniform(0, side, (1500, 2)), "A"); d.add_points(r.uniform(0, side, (4000, 2)), "B")
    hx = np.where(r.random(4000) < .75, r.uniform(0, side/2, 4000), r.uniform(side/2, side, 4000)); d.add_points(np.c_[hx, r.uniform(0, side, 4000)], "C"); d.estimate_boundary(); kw = dict(radius_of_interest=100, kernel_radius=150, kernel_sigma=50, mesh_step=10)
    xyA = ms.query.get_centroids(d, ("Collection", "A"))[0]; one = ms.spatial_statistics.topographical_correlation_map(d, ("Collection", "A"), ("Collection", "B"), **kw); two = ms.spatial_statistics.topographical_correlation_map(d, ("Collection", "A"), ("Collection", "C"), **kw); n = len(one) // 4
    K = np.linspace(-150, 150, 30); w = np.exp(-(K[None]**2 + K[:, None]**2) / 5000).sum() * len(xyA) / (side / 10)**2; a, l, r_ = np.nanmean(one[n:-n, n:-n]) / w, np.nanmean(two[n:-n, 20:80]) / w, np.nanmean(two[n:-n, -80:-20]) / w
    print(f"TCM check: random {a:+.3f} (expect ~0) | dense half {l:+.3f} (expect ~+0.125) | sparse half {r_:+.3f} (expect ~-0.25)"); assert abs(a) < .05 and .07 < l < .18 and -.36 < r_ < -.15, "MuSpAn TCM is not behaving"

def load(t):
    tis = pd.read_parquet(CACHE/"cells.parquet", columns=["tissue"]).tissue.to_numpy(); ix = np.flatnonzero(tis == t)
    c = pd.read_parquet(CACHE/"cells.parquet", columns=["x_um", "y_um", "total_umi", "c2l_consolidated"]).iloc[ix].reset_index(drop=True)
    z = pd.read_parquet(HZ/"zones.parquet", columns=["zone", "gi_z", "dist_zone_um"]).iloc[ix].reset_index(drop=True)
    r = pd.read_parquet(REC/"receivers.parquet").iloc[ix].reset_index(drop=True); P = sp.load_npz(CACHE/"panel_counts.npz").tocsr()[ix].tocsc()
    return pd.concat([c, z], axis=1), r, P

def simpler(polys, tol=12, min_hole=8000):
    """Outline detail below ~12 um does not matter at 20-um annuli and dominates MuSpAn's area correction."""
    out = []
    for p in polys:
        p = p.simplify(tol); p = max(p.geoms, key=lambda g: g.area) if p.geom_type != "Polygon" else p
        out.append(type(p)(p.exterior, [h for h in p.interiors if type(p)(h).area >= min_hole]))
    return out

def build(t, ax, c, r, P, genes, tissue, zones, rng):
    """The muspan domain for one family in one section."""
    d = AXES[ax]; lig = np.asarray(P[:, [genes.index(g) for g in d["ligands"]]].sum(1)).ravel(); src = lig > 0; rcv = r[d["receivers"]].to_numpy()
    q = pd.qcut(c.total_umi.rank(method="first"), 40, labels=False).to_numpy(); pick = lambda m, n: rng.choice(np.flatnonzero(m), min(n, int(m.sum())), replace=False)
    iS, iR = pick(src, N_SRC), pick(rcv, N_RCV); iC = np.concatenate([rng.choice(np.flatnonzero((q == b) & ~rcv), int((q[iR] == b).sum())) for b in np.unique(q[iR])]) if len(iR) else iR
    dom = ms.domain(f"{t} {ax}", unit_of_length="um"); xy = c[["x_um", "y_um"]].to_numpy()
    for nm, i in (("Sources", iS), ("Receivers", iR), ("Control cells", iC)): dom.add_points(xy[i], nm)
    i = np.r_[iS, iR, iC]; n_pts = len(i)
    dom.add_labels("role", np.r_[np.full(len(iS), "source"), np.full(len(iR), "receiver"), np.full(len(iC), "control")])
    dom.add_labels("cell_type", c.c2l_consolidated.to_numpy()[i].astype(str)); dom.add_labels("in_hot_zone", np.where(c.zone.to_numpy()[i], "yes", "no"))
    dom.add_labels("ligand_per_10k", 1e4 * lig[i] / c.total_umi.to_numpy()[i]); dom.add_labels("ifng_gi_z", c.gi_z.to_numpy()[i].astype(float)); dom.add_labels("dist_to_zone_um", c.dist_zone_um.to_numpy()[i].astype(float))
    with contextlib.redirect_stdout(io.StringIO()):
        dom.add_shapes_with_internal_holes([(xy_of(p.exterior), [xy_of(h) for h in p.interiors]) for p in tissue], "Tissue")
        if len(zones): dom.add_shapes_with_internal_holes([(xy_of(p.exterior), [xy_of(h) for h in p.interiors]) for p in zones], "IFNg hot zones")
    return dom, dict(n_src=int(src.sum()), n_rcv=int(rcv.sum()), n_src_used=len(iS), n_rcv_used=len(iR)), (iS, iR, iC), xy

def norm_tcm(dom, a, b, xyA, kw):
    """MuSpAn TCM divided by the local number of sources: mean mark in [-1, 1], comparable across sections.
    +1 = at least 5x more B than average within 100 um of the local sources, -1 = at most 1/5."""
    with contextlib.redirect_stdout(io.StringIO()): T = ms.spatial_statistics.topographical_correlation_map(dom, a, b, include_boundaries=("Collection", "Tissue"), **kw)
    bb, h = dom.bounding_box, kw["mesh_step"]; gx = np.arange(bb[0, 0] + h/2, bb[1, 0] + h/2, h); gy = np.arange(bb[0, 1] + h/2, bb[1, 1] + h/2, h)
    n = int(2 * kw["kernel_radius"] / h); k = np.linspace(-kw["kernel_radius"], kw["kernel_radius"], n); K = np.exp(-(k[None]**2 + k[:, None]**2) / (2 * kw["kernel_sigma"]**2)); W = np.zeros((len(gy) + 2*n, len(gx) + 2*n))
    for jx, jy in zip(np.abs(gx[None] - xyA[:, :1]).argmin(1), np.abs(gy[None] - xyA[:, 1:]).argmin(1)): W[jy + n//2:jy + n//2 + n, jx + n//2:jx + n//2 + n] += K
    W = W[n:-n, n:-n][:T.shape[0], :T.shape[1]]; return np.where(W > 3, T / np.maximum(W, 1e-9), np.nan), (float(bb[0, 0]), float(bb[0, 1]))

def one(a):
    t, ax = a; t0 = time.time(); rng = np.random.default_rng(SEED); c, r, P = load(t); genes = pd.read_csv(CACHE/"panel_genes.csv").gene.tolist()
    T = gpd.read_parquet(HZ/"tissue_polygons.parquet"); Z = gpd.read_parquet(HZ/"zone_polygons.parquet")
    dom, meta, (iS, iR, iC), xy = build(t, ax, c, r, P, genes, simpler(T[T.tissue == t].geometry), list(Z[Z.tissue == t].geometry), rng)
    (MUS/"domains"/ax).mkdir(parents=True, exist_ok=True); ms.io.save_domain(dom, name_of_file=t, path_to_save=str(MUS/"domains"/ax), save_summary=False)
    out = dict(tissue=t, axis=ax, **meta); rows = []
    if meta["n_rcv_used"] < 30 or meta["n_src_used"] < 30: return out, rows, None
    A, B, C = ("Collection", "Sources"), ("Collection", "Receivers"), ("Collection", "Control cells"); kw = dict(include_boundaries=("Collection", "Tissue"), max_R=MAX_R, annulus_step=STEP, annulus_width=STEP, exclude_zero=True)
    with contextlib.redirect_stdout(io.StringIO()):
        rr, g = ms.spatial_statistics.cross_pair_correlation_function(dom, A, B, **kw); _, gc = ms.spatial_statistics.cross_pair_correlation_function(dom, A, C, **kw)
    rows = [dict(tissue=t, axis=ax, r_um=float(x) + STEP/2, g=float(u), g_control=float(v)) for x, u, v in zip(rr, g, gc)]
    tr, o = norm_tcm(dom, A, B, xy[iS], TCM_KW); tc, _ = norm_tcm(dom, A, C, xy[iS], TCM_KW)
    np.savez_compressed(MUS/"tcm"/f"{t}__{ax}.npz", receivers=tr.astype(np.float16), controls=tc.astype(np.float16), origin=np.array(o), step=TCM_KW["mesh_step"])
    out.update(seconds=round(time.time() - t0)); return out, rows, None

def redo_tcm(a):
    """TCM only, from a saved domain."""
    t, ax = a; f = MUS/"domains"/ax/f"{t}.muspan"
    if not f.exists(): return
    dom = ms.io.load_domain(path_to_domain=str(f), print_summary=False, print_metadata=False) if "print_metadata" in ms.io.load_domain.__code__.co_varnames else ms.io.load_domain(str(f)); A, B, C = ("Collection", "Sources"), ("Collection", "Receivers"), ("Collection", "Control cells")
    xyA = ms.query.get_centroids(dom, A)[0]; nB = len(dom.collections["Receivers"]["objects"]) if "Receivers" in dom.collections else 0
    if nB < 30 or len(xyA) < 30: return
    tr, o = norm_tcm(dom, A, B, xyA, TCM_KW); tc, _ = norm_tcm(dom, A, C, xyA, TCM_KW); np.savez_compressed(MUS/"tcm"/f"{t}__{ax}.npz", receivers=tr.astype(np.float16), controls=tc.astype(np.float16), origin=np.array(o), step=TCM_KW["mesh_step"])

def summarize():
    """Mouse-level test of the PCF ratio: are receivers closer to their ligand's sources than matched cells, and does it fade with distance?"""
    import itertools
    Q = pd.read_csv(MUS/"cross_pcf.csv", dtype={"tumor_loc": str}); Q = Q[Q.condition != "NoTx"]; Q["mouse"] = Q.condition + Q.animal.str.rsplit("_", n=1).str[1]; Q["l"] = np.log2(Q.ratio.clip(lower=.05))
    flip = lambda v: float((np.abs(np.array(list(itertools.product([1, -1], repeat=len(v))), np.int8) @ v) >= abs(v.sum()) - 1e-9).mean()); rows = []
    for ax in AXES:
        x = Q[Q.axis == ax]; a = x[x.r_um < 60].groupby(["mouse", "tissue"]).l.mean().groupby("mouse").mean(); b = x[(x.r_um > 140) & (x.r_um < 200)].groupby(["mouse", "tissue"]).l.mean().groupby("mouse").mean(); d = (a - b).dropna(); a = a.dropna()
        rows.append(dict(axis=ax, receivers=AXES[ax]["receivers"], n_mice=len(a), ratio_0_60um=2**a.mean(), mice_above_1=int((a > 0).sum()), p_near=flip(a.to_numpy()), ratio_140_200um=2**b.mean(), p_fades_with_distance=flip(d.to_numpy())))
    S = pd.DataFrame(rows); S.to_csv(MUS/"pcf_summary.csv", index=False); print("\nMuSpAn proximity, mouse as the unit (treated):"); print(S.round(4).to_string(index=False))

if __name__ == "__main__":
    if sys.argv[1:2] == ["--summary"]: summarize(); sys.exit()
    check_tcm_fix()
    if sys.argv[1:2] == ["--tcm-only"]:
        D = pd.read_csv(CACHE/"design.csv"); t0 = time.time()
        with ProcessPoolExecutor(10) as ex: list(ex.map(redo_tcm, [(t, ax) for ax in AXES for t in D.tissue]))
        print(f"TCM rebuilt from saved domains, {time.time()-t0:.0f}s"); sys.exit()
    for d in ("domains", "tcm"): (MUS/d).mkdir(parents=True, exist_ok=True)
    D = pd.read_csv(CACHE/"design.csv", dtype={"tumor_loc": str}).set_index("tissue"); jobs = [(t, ax) for ax in AXES for t in D.index]
    if len(sys.argv) > 1: jobs = [j for j in jobs if j[0] in sys.argv[1:]]
    meta, pcf, t0 = [], [], time.time()
    with ProcessPoolExecutor(10) as ex:
        fs = {ex.submit(one, j): j for j in jobs}
        for k, f in enumerate(as_completed(fs), 1):
            m, rws, _ = f.result(); meta.append(m); pcf += rws
            if k % 16 == 0 or k == len(jobs): print(f"  {k}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)
    sfx = "_test" if len(sys.argv) > 1 else ""
    pd.DataFrame(meta).join(D[["condition", "tumor_loc", "animal"]], on="tissue").sort_values(["axis", "tissue"]).to_csv(MUS/f"domain_census{sfx}.csv", index=False)
    Q = pd.DataFrame(pcf).join(D[["condition", "tumor_loc", "animal"]], on="tissue"); Q["ratio"] = Q.g / Q.g_control; Q.sort_values(["axis", "tissue", "r_um"]).to_csv(MUS/f"cross_pcf{sfx}.csv", index=False)
    x = Q[(Q.condition != "NoTx")].groupby(["axis", "r_um"]).ratio.median().unstack().reindex(AXES); print("\nreceivers vs depth-matched controls around ligand sources, g ratio by distance (treated, median):"); print(x.round(2).to_string())
    if not sfx: summarize(); json.dump(dict(stage="05", domains=len(jobs)), open(STATE/"05_done.json", "w"))
    print("STAGE 05 DONE")
