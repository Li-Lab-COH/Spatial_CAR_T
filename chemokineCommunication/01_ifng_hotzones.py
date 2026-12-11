# %% [markdown]
# # 01 - IFN-gamma hot zones (Getis-Ord Gi*)
#
# **Definition.** Gi* on segmented cells (binary kNN, self included, k = 25, about 30 um) of the
# Hallmark IFN-gamma response **with every chemokine ligand and receptor removed**, depth-regressed
# within section. A hot zone is the **top 5% of Gi* z within its section**: the project's standing
# rule (`rtAdvantage/spatialValidation/README.md`), so zones are the same size everywhere and no
# cell-type label or FDR cut defines them.
#
# **What a relative zone can and cannot say.** Every section has a hottest 5%, including untreated
# tumors with almost no IFN-gamma activity. So "what is in the zone" compares each section with
# itself, and the *amount* of IFN-gamma has to be read from the score, which is reported beside it.
#
# **Checks written out here**
# * `Ifng` itself is not in the score. If the zones are IFN-gamma territory it should be enriched.
# * Zones built with and without the chemokine genes must agree, or the removal changed the question.
# * Alternative zones (k, zone size, no depth regression, FDR rule of the R01 figures) are all saved
#   per cell, so later stages can test whether any conclusion depends on the definition.
#
# Outputs: `hotzones/zones.parquet` (per cell), `zone_polygons.parquet`, `tissue_polygons.parquet`,
# `zone_summary.csv`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, shapely
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

PROJ = Path("/Users/janzules/Roselab/Spatial/CAR_T")
OUT = PROJ/"results/chemokine_communication"; CACHE, HZ, STATE = OUT/"cache", OUT/"hotzones", OUT/"_state"
K_PRIM, Q_PRIM = 25, 0.05

cells = pd.read_parquet(CACHE/"cells.parquet"); P = sp.load_npz(CACHE/"panel_counts.npz").tocsr()
genes = pd.read_csv(CACHE/"panel_genes.csv").gene.tolist(); J = {g: i for i, g in enumerate(genes)}
D = pd.read_csv(CACHE/"design.csv", dtype={"tumor_loc": str}).set_index("tissue")

# %% [markdown]
# ## 1. Gi* and the zone definitions

# %%
def depth_regress(y, lu):
    a, b = np.polyfit(lu, y, 1); return y - (a * lu + b) + y.mean()

def gistar(v, idx):
    """Project Gi* (Spatial_Org_Analysis/gistar_utils.py): binary weights, self included."""
    n, sw, s = len(v), idx.shape[1], v.std()
    return (v[idx].sum(1) - v.mean() * sw) / (s * np.sqrt((n * sw - sw**2) / (n - 1))) if s > 0 else np.zeros(n)

def outline(xy, grow, shrink, simplify, min_area, min_hole):
    """Cells -> polygons: grow each cell, merge, pull back. Holes and fragments below the cuts are dropped."""
    u = shapely.simplify(shapely.buffer(shapely.union_all(shapely.buffer(shapely.points(xy), grow, quad_segs=3)), -shrink), simplify)
    return [shapely.Polygon(p.exterior, [h for h in p.interiors if shapely.Polygon(h).area >= min_hole])
            for p in shapely.get_parts(u) if p.geom_type == "Polygon" and p.area >= min_area]

top = lambda z, q: z >= np.quantile(z, 1 - q)
jac = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
DEFS = ["zone", "zone_q025", "zone_q10", "zone_q20", "zone_k10", "zone_k50", "zone_nodepthreg", "zone_withChem", "zone_panel", "zone_FDR_k10"]
rec = {c: np.zeros(len(cells), bool) for c in DEFS}
zstar = np.full(len(cells), np.nan, np.float32); local = zstar.copy(); zdep = zstar.copy()
zone_id = np.full(len(cells), -1, np.int32); dist_zone = zstar.copy(); rows, zpoly, tpoly = [], [], []

for t, ix in cells.groupby("tissue").indices.items():
    d = cells.iloc[ix]; xy = d[["x_um", "y_um"]].to_numpy(); U = d.total_umi.to_numpy(); lu = np.log10(np.maximum(U, 1))
    dist, nb = cKDTree(xy).query(xy, 51, workers=-1)
    score = d.IFNg_noChem.to_numpy(float); y = depth_regress(score, lu); N = {k: nb[:, :k+1] for k in (10, 25, 50)}
    z = {k: gistar(y, N[k]) for k in N}; zp = z[K_PRIM]
    zd = {"zone": top(zp, Q_PRIM), "zone_q025": top(zp, .025), "zone_q10": top(zp, .10), "zone_q20": top(zp, .20),
          "zone_k10": top(z[10], .05), "zone_k50": top(z[50], .05),
          "zone_nodepthreg": top(gistar(score, N[25]), .05),
          "zone_withChem": top(gistar(depth_regress(d.IFNg_hallmark.to_numpy(float), lu), N[25]), .05),
          "zone_panel": top(gistar(depth_regress(d.IFNg_panel_noChem.to_numpy(float), lu), N[25]), .05),
          "zone_FDR_k10": (z[10] > 0) & (multipletests(norm.sf(z[10]), method="fdr_bh")[1] < .05)}
    for c in DEFS: rec[c][ix] = zd[c]
    h = zd["zone"]; zstar[ix] = zp; local[ix] = score[N[25]].mean(1); zdep[ix] = gistar(lu, N[25])
    # polygons: tissue (with tears and holes) and the zones; zones under ~25 cells are kept as cells but not drawn as shapes
    T = outline(xy, 15, 8, 6, 2e4, 3000); Z = outline(xy[h], 14, 7, 3, 2500, 1500)
    for p in T: tpoly.append(dict(tissue=t, geometry=p))
    for j, p in enumerate(Z):
        inside = np.flatnonzero(shapely.contains_xy(p, xy[:, 0], xy[:, 1])); zone_id[ix[inside]] = j
        zpoly.append(dict(tissue=t, zone_id=j, n_cells=len(inside), area_um2=p.area, mean_score=float(score[inside].mean()), geometry=p))
    dist_zone[ix] = cKDTree(xy[h]).query(xy, workers=-1)[0]           # um to the nearest hot-zone cell
    rate = lambda g, m: 1e4 * P[ix][m][:, J[g]].sum() / U[m].sum()
    lfc = lambda g: float(np.log2((rate(g, h) + .01) / (rate(g, ~h) + .01)))
    rows.append(dict(tissue=t, **D.loc[t, ["condition", "tumor_loc", "animal"]].to_dict(), n_cells=len(ix), median_umi=float(np.median(U)),
                     k25_radius_um=float(np.median(dist[:, 25])), n_zones=len(Z), zone_area_mm2=sum(p.area for p in Z) / 1e6,
                     tissue_mm2=sum(p.area for p in T) / 1e6, largest_zone_mm2=max((p.area for p in Z), default=0) / 1e6,
                     score_in=score[h].mean(), score_out=score[~h].mean(), panel_rate_in=sum(rate(g, h) for g in ("Gbp2", "Gbp5", "Irf1", "Stat1")),
                     panel_rate_out=sum(rate(g, ~h) for g in ("Gbp2", "Gbp5", "Irf1", "Stat1")), Ifng_log2=lfc("Ifng"),
                     r_with_depth=np.corrcoef(zp, zdep[ix])[0, 1], pct_FDR_hot=100 * zd["zone_FDR_k10"].mean(),
                     **{f"J_{c[5:]}": jac(h, zd[c]) for c in ("zone_k10", "zone_k50", "zone_nodepthreg", "zone_withChem", "zone_panel")}))
S = pd.DataFrame(rows)

# %% [markdown]
# ## 2. Save and summarize

# %%
O = pd.DataFrame(dict(gi_z=zstar, ifng_local=local, depth_gi_z=zdep, zone_id=zone_id, dist_zone_um=dist_zone, **rec)); O.insert(0, "tissue", cells.tissue.values)
O.to_parquet(HZ/"zones.parquet", index=False); S.to_csv(HZ/"zone_summary.csv", index=False)
gpd.GeoDataFrame(zpoly).to_parquet(HZ/"zone_polygons.parquet"); gpd.GeoDataFrame(tpoly).to_parquet(HZ/"tissue_polygons.parquet")
ORDER = ["NoTx", "CyT72", "RTCyT72", "CyPSCA", "RTCyPSCA"]
g = S.groupby(["tumor_loc", "condition"])[["score_in", "score_out", "panel_rate_in", "panel_rate_out", "Ifng_log2", "n_zones", "zone_area_mm2", "pct_FDR_hot", "r_with_depth"]].mean()
print(g.reindex([(l, c) for l in "12" for c in ORDER]).round(2).to_string())
print("\nhow far each alternative definition moves the zone (Jaccard with the primary zone; two random 5% zones = 0.026)")
print(S[[c for c in S if c.startswith("J_")]].describe().loc[["min", "50%", "max"]].round(2).to_string())
print(f"\nIfng (not in the score) enriched in the zone: {(S.Ifng_log2 > 0).sum()} of {len(S)} sections, median {2**S.Ifng_log2.median():.1f}x")
json.dump(dict(stage="01", k=K_PRIM, q=Q_PRIM), open(STATE/"01_done.json", "w")); print("STAGE 01 DONE")
