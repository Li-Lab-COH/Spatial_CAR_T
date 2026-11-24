# %% [markdown]
# # 11 - Spatial maps of the CD73 / MHC-II / cytotoxic / IFN-g dissociation
#
# Stage 10 found, in numbers, that the MHC-II and cytotoxic zones **exclude** CD73 territory
# (cross-PCF g at 0-25 um = 0.053 and 0.465) while the IFN-g zone **coexists** with it (1.33).
# This renders that on tissue.
#
# **Style** follows `Selection_Analysis/Pathway_Visualization.ipynb` ("Two pathways"): cell
# boundary polygons over the H&E. The H&E registration comes from the transform that notebook
# uses - and note where it lives, because it is not where you would look first:
#
# * the **scale** is on the *shapes* node (`shapes/<tissue>_cell_boundaries/zarr.json`,
#   `coordinateTransformations[0].scale`, e.g. 0.23416 for CyPSCA_1_1);
# * the **translation** is on the *image* node, as the first element of its transform sequence.
#
# Both map into the `downscale_to_hires` space. Full-res px x scale = hires px, then the image
# occupies `[tx, tx+w] x [ty, ty+h]` there. My coordinates are um = full-res px x 0.34, so
# full-res px = um / 0.34. (An earlier pass gave up on the H&E underlay because only the image
# node was checked, which carries a translation and an *identity* scale.)
#
# Columns: the CD73 Gi* z map itself, then CD73-hot vs each program zone. Overlap is printed on
# every panel, with the chance value for two independent 5% zones (0.0026 of cells).
#
# Outputs: `figures/F11_*`.

# %%
import warnings; warnings.filterwarnings("ignore")
import json
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, zarr
from scipy.spatial import cKDTree
from shapely.affinity import scale as shapely_scale
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
ZROOT = PROJ/"data/zarrFiles/1_C2l_annotations_400"
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, HOT, FIG = OUT/"qc", OUT/"hotspots", OUT/"figures"
K_PRIM, Q, MPP = 25, 0.05, 0.34

# palette: dark H&E, magenta = the brake, lime = the program, white = both
C_CD73, C_PROG, C_BOTH, C_REST = "#ff2e88", "#b6ff2e", "#ffffff", "#9aa0a6"
C_COLD = "#2ec4ff"   # CD73 COLD, to match the blue of the Gi* z map
CHANCE = Q*Q

MAN = pd.read_csv(QC/"sample_manifest.csv", dtype={"tumor_loc": str, "replicate_num": str})
Z = pd.read_parquet(HOT/f"gistar_z_k{K_PRIM}.parquet")
g = zarr.open_group(str(ZROOT/"tables/segmentation_counts"), mode="r")
Z["cell_id"] = np.asarray(g["obs"]["_index"][:]).astype(object)

PROGS = [("MHCII_custom", "MHC-II"), ("Cytotoxic_custom", "cytotoxic"), ("IFNg_custom", "IFN-γ")]
CD73F = "g_Nt5e__dreg"
for f in [CD73F] + [p for p, _ in PROGS]:
    col = f"z__{f}"
    Z[f"hot_{f}"] = Z[col] >= Z.groupby("tissue")[col].transform(lambda v: v.quantile(1-Q))
    Z[f"cold_{f}"] = Z[col] <= Z.groupby("tissue")[col].transform(lambda v: v.quantile(Q))


def tissue_transform(tis):
    """(scale, tx, ty). Scale from the SHAPES node, translation from the IMAGE node."""
    sh = json.load(open(ZROOT/"shapes"/f"{tis}_cell_boundaries"/"zarr.json"))
    scale = float(sh["attributes"]["coordinateTransformations"][0]["scale"][0])
    im = json.load(open(ZROOT/"images"/f"{tis}_hires_tissue_image"/"zarr.json"))
    tr = im["attributes"]["ome"]["multiscales"][0]["coordinateTransformations"][0]
    t = tr["transformations"][0]["translation"]          # (c, y, x)
    return scale, float(t[2]), float(t[1])


def load_section(tis):
    d = Z[Z.tissue == tis].copy()
    gdf = gpd.read_parquet(ZROOT/"shapes"/f"{tis}_cell_boundaries"/"shapes.parquet")
    gdf = gdf.set_index("cell_id") if "cell_id" in gdf.columns else gdf
    scale, tx, ty = tissue_transform(tis)
    gdf["geometry"] = gdf.geometry.apply(lambda q: shapely_scale(q, xfact=scale, yfact=scale,
                                                                 origin=(0, 0)))
    d = d.set_index("cell_id")
    keep = gdf.index.intersection(d.index)
    gdf = gdf.loc[keep]
    img = np.transpose(np.asarray(zarr.open(str(ZROOT/"images"/f"{tis}_hires_tissue_image"/"0"),
                                            mode="r")[:]), (1, 2, 0))
    return d.loc[keep], gdf, img, (tx, ty)


def frame(ax, img, tx, ty, gdf, he_alpha=0.55):
    h, w = img.shape[:2]
    ax.imshow(img, extent=[tx, tx+w, ty+h, ty], origin="upper", alpha=he_alpha,
              interpolation="bilinear", zorder=0)
    ax.imshow(np.zeros((2, 2, 4), dtype=float) + np.array([0, 0, 0, 0.38]),
              extent=[tx, tx+w, ty+h, ty], origin="upper", zorder=1)   # darken the H&E
    b = gdf.total_bounds
    cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
    r = max(b[2]-b[0], b[3]-b[1])/2 * 1.04
    ax.set_xlim(cx-r, cx+r); ax.set_ylim(cy+r, cy-r)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)


# %% [markdown]
# ## Quantify the headline across all 32 sections, not just the three shown
#
# The CD73 **cold** zone and a program zone can genuinely share cells, so Jaccard is meaningful
# here (unlike the hot-vs-hot columns). Chance for two independent 5% zones is 0.026.

# %%
import itertools
EFFD = {"PSCA Tu1": [("no RT", ("CyPSCA", "CyT72", "1")), ("RT", ("RTCyPSCA", "RTCyT72", "1"))],
        "PSCA Tu2": [("no RT", ("CyPSCA", "CyT72", "2")), ("RT", ("RTCyPSCA", "RTCyT72", "2"))],
        "RT Tu1": [("PSCA", ("RTCyPSCA", "CyPSCA", "1")), ("TAG72", ("RTCyT72", "CyT72", "1"))],
        "RT Tu2": [("PSCA", ("RTCyPSCA", "CyPSCA", "2")), ("TAG72", ("RTCyT72", "CyT72", "2"))]}
def _ab(df, col, A, B, site):
    dd = df[(df.tumor_loc.astype(str) == site) & df.condition.isin([A, B])]
    a = dd.loc[dd.condition == A, col].dropna().to_numpy(float)
    b = dd.loc[dd.condition == B, col].dropna().to_numpy(float)
    return (a, b) if len(a) >= 2 and len(b) >= 2 else None
def _aff(a, b):
    y = np.r_[a, b]; k, n = len(a), len(a)+len(b); mm = n-k; ar = np.arange(n)
    cmb = list(itertools.combinations(range(n), k))
    v = np.empty(len(cmb)); c_ = np.empty(len(cmb))
    for i, cc in enumerate(cmb):
        msk = np.isin(ar, cc); v[i] = y[msk].mean() - y[~msk].mean()
        j = sum(1 for q in cc if q < k); c_[i] = -(j/k - (k-j)/mm)
    i0 = cmb.index(tuple(range(k)))
    o = np.r_[i0, np.delete(np.arange(len(cmb)), i0)]
    return v[o], c_[o]
def _p(v): return float(np.mean(np.abs(v) >= abs(v[0]) - 1e-12))
def _cmb(ps):
    V, C = ps[0]
    for k, (vb, cb) in enumerate(ps[1:], start=2):
        V = ((V[:, None]*(k-1)+vb[None, :])/k).ravel(); C = ((C[:, None]*(k-1)+cb[None, :])/k).ravel()
    return V, C
def _inv(V, C, alpha=0.05, grid=1201):
    if 2.0/len(V) > alpha: return np.nan, np.nan
    est = V[0]; sp = max(np.abs(V).max(), abs(est))*3+1e-9
    ds = np.linspace(est-sp, est+sp, grid); S = V[None, :]+ds[:, None]*C[None, :]
    ok = ds[(np.abs(S) >= np.abs(S[:, :1])-1e-12).mean(1) > alpha]
    if not len(ok): return np.nan, np.nan
    h = ds[1]-ds[0]; return float(ok.min()-h/2), float(ok.max()+h/2)

CHANCE_J = CHANCE/(2*Q-CHANCE)
rows = []
for tis, dd in Z.groupby("tissue"):
    cold = dd["cold_" + CD73F].to_numpy(); hot = dd["hot_" + CD73F].to_numpy()
    for f, lab in PROGS:
        b = dd["hot_" + f].to_numpy()
        rows.append(dict(tissue=tis, program=lab,
                         jac_cold=(cold & b).sum()/max((cold | b).sum(), 1),
                         jac_hot=(hot & b).sum()/max((hot | b).sum(), 1)))
J = pd.DataFrame(rows).merge(MAN[["tissue", "condition", "tumor_loc"]], on="tissue")
J["fold_cold"] = J.jac_cold / CHANCE_J
(OUT/"key_findings").mkdir(exist_ok=True)
J.to_csv(OUT/"key_findings"/"D_cold_zone_coincidence.csv", index=False)
print("\nCD73-COLD coincidence with each program zone (Jaccard / chance), median per arm:")
print(J.pivot_table(index="condition", columns="program", values="fold_cold",
                    aggfunc="median").round(2).to_string(), flush=True)
eff = []
for lab, dd in J.groupby("program"):
    for e, strata in EFFD.items():
        cc = [_ab(dd, "fold_cold", *cell) for _, cell in strata]
        cc = [x for x in cc if x is not None]
        if len(cc) != 2: continue
        V, C = _cmb([_aff(*x) for x in cc]); lo, hi = _inv(V, C)
        eff.append(dict(program=lab, effect=e, est=float(V[0]), lo=lo, hi=hi, p=_p(V)))
EJ = pd.DataFrame(eff); EJ.to_csv(OUT/"key_findings"/"D_cold_zone_effects.csv", index=False)
print("\nEffect on (Jaccard / chance) of the CD73-COLD zone with each program zone:")
print(EJ.sort_values("p").round(3).to_string(index=False), flush=True)
_h = EJ[(EJ.program == "MHC-II") & (EJ.effect == "PSCA Tu1")]
HEADTXT = (f"PSCA minus TAG72 at Tu1:  {_h.iloc[0].est:+.1f}x chance "
           f"[{_h.iloc[0].lo:+.1f}, {_h.iloc[0].hi:+.1f}],  p = {_h.iloc[0].p:.4f}"
           ) if len(_h) else ""

SECTIONS = [s for s in ["RTCyPSCA_1_3", "CyPSCA_1_3", "CyT72_1_4"] if (Z.tissue == s).any()]
ARM_LAB = {"CyPSCA": "PSCA", "CyT72": "TAG72", "RTCyPSCA": "RT+PSCA",
           "RTCyT72": "RT+TAG72", "NoTx": "NoTx"}

fig, axs = plt.subplots(len(SECTIONS), 5, figsize=(24.5, 5.1*len(SECTIONS)))
axs = np.atleast_2d(axs)
fig.patch.set_facecolor("white")
for ri, tis in enumerate(SECTIONS):
    d, gdf, img, (tx, ty) = load_section(tis)
    cond = MAN.loc[MAN.tissue == tis, "condition"].iloc[0]
    site = MAN.loc[MAN.tissue == tis, "tumor_loc"].iloc[0]
    print(f"  {tis}: {len(d):,} cells", flush=True)

    # --- column 0: the CD73 Gi* z map, hot AND cold ---
    ax = axs[ri, 0]; frame(ax, img, tx, ty, gdf, he_alpha=0.42)
    zz = d[f"z__{CD73F}"].to_numpy()
    lim = float(np.percentile(np.abs(zz), 99))
    sel = (np.abs(zz) >= np.percentile(np.abs(zz), 80))
    gdf.loc[sel].plot(ax=ax, column=zz[sel], cmap="RdBu_r",
                      norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim),
                      linewidth=0, alpha=0.92, zorder=2)
    ax.set_title(f"CD73 Gi* z    —    {ARM_LAB.get(cond, cond)}  Tu{site}",
                 fontsize=12, weight="bold", color="#b03a2e", loc="left", pad=6)
    ax.text(0.01, -0.025, f"{tis}   |   red = CD73 hot, blue = CD73 cold   |   top 20% |z| shown",
            transform=ax.transAxes, fontsize=7.6, color="#666", va="top")

    # --- column 1: the CD73 COLD zone against MHC-II hot ---
    xy = np.c_[d.x_um.to_numpy()/MPP, d.y_um.to_numpy()/MPP] * tissue_transform(tis)[0]
    a = d[f"hot_{CD73F}"].to_numpy()
    cold = d[f"cold_{CD73F}"].to_numpy()
    ax = axs[ri, 1]; frame(ax, img, tx, ty, gdf)
    b = d["hot_MHCII_custom"].to_numpy()
    for msk, col, z in [(cold & ~b, C_COLD, 2), (b & ~cold, C_PROG, 3), (cold & b, C_BOTH, 4)]:
        if msk.sum(): gdf.loc[msk].plot(ax=ax, color=col, linewidth=0, alpha=0.95, zorder=z)
    jac = (cold & b).sum()/max((cold | b).sum(), 1)
    ax.set_title("CD73 COLD  vs  MHC-II", fontsize=12, weight="bold", color="#1b2631",
                 loc="left", pad=6)
    ax.text(0.01, -0.025, f"Jaccard {jac:.3f}   ({jac/(CHANCE/(2*Q-CHANCE)):.1f}\u00d7 chance)"
                          f"   |   overlap {100*(cold & b).mean():.2f}% of cells",
            transform=ax.transAxes, fontsize=7.6,
            color="#1a7f37" if jac > CHANCE/(2*Q-CHANCE)*1.5 else "#b03a2e",
            va="top", weight="bold")

    # --- columns 2-4: CD73 HOT vs each program zone ---
    # Jaccard is the wrong statistic here - it only counts the SAME cells, and no zone pair
    # shares cells. What separates these panels is DISTANCE: how far a program-hot cell sits
    # from the nearest CD73-hot cell. That is what the cross-PCF is measuring.
    tree = cKDTree(xy[a]) if a.sum() else None
    for ci, (f, lab) in enumerate(PROGS, start=2):
        ax = axs[ri, ci]; frame(ax, img, tx, ty, gdf)
        b = d[f"hot_{f}"].to_numpy()
        both, onlyA, onlyB = a & b, a & ~b, ~a & b
        for msk, col, z in [(onlyA, C_CD73, 2), (onlyB, C_PROG, 3), (both, C_BOTH, 4)]:
            if msk.sum():
                gdf.loc[msk].plot(ax=ax, color=col, linewidth=0, alpha=0.95, zorder=z)
        md = np.nan
        if tree is not None and b.sum():
            md = float(np.median(tree.query(xy[b], k=1)[0])) / tissue_transform(tis)[0] * MPP
        ax.set_title(f"CD73 hot  vs  {lab}", fontsize=12, weight="bold", color="#1b2631",
                     loc="left", pad=6)
        ax.text(0.01, -0.025, f"median distance to nearest CD73-hot cell: "
                              f"{md:,.0f} \u00b5m", transform=ax.transAxes, fontsize=7.6,
                color="#1a7f37" if md < 200 else "#b03a2e", va="top", weight="bold")

h = [Patch(fc=C_CD73, label="CD73 hot only"), Patch(fc=C_COLD, label="CD73 COLD only"),
     Patch(fc=C_PROG, label="program hot only"), Patch(fc=C_BOTH, ec="#999", label="both")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=11,
           bbox_to_anchor=(0.5, -0.012))
fig.suptitle("MHC-II and cytotoxic zones sit in CD73-COLD tissue — and only under PSCA",
             fontsize=17, color="#c0392b", weight="bold", y=1.005, x=0.5)
fig.text(0.5, 0.986, "Gi* zones, top (or bottom) 5% of z within section, k=25 (≈30 µm); "
                     "CD73 is the depth-regressed field.    " + HEADTXT,
         ha="center", fontsize=10, color="#444")
fig.text(0.5, 0.969, "Columns 3-5: no two hot zones share cells, so what separates them is "
                     "DISTANCE, not overlap. Over all 32 sections the cross-PCF gives "
                     "g(0-25 µm) = 0.053 MHC-II×CD73, 0.465 cytotoxic×CD73, "
                     "1.33 IFN-γ×CD73; the three sections shown do not each reproduce "
                     "that ordering.", ha="center", fontsize=8.8, color="#888")
fig.tight_layout(rect=[0, 0.012, 1, 0.975])
fig.savefig(FIG/"F11_dissociation_maps.png", dpi=190, bbox_inches="tight")
fig.savefig(FIG/"F11_dissociation_maps.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote F11_dissociation_maps", flush=True)
json.dump(dict(stage="11", status="done", sections=SECTIONS),
          open(OUT/"_state"/"11_done.json", "w"), indent=2)
print("STAGE 11 DONE", flush=True)
