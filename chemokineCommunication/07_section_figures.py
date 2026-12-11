# %% [markdown]
# # 07 - One page per section, all sections, in the R01 deck style
#
# Same format as `figures/R01_submission/SPP1_CD44_wholeSection_allSections/hotspots_allSections.pdf`:
# one page per tissue section, ordered by condition, rounded cells on the darkened H&E, color scales
# **fixed across sections** so pages compare directly.
#
# * `IFNg_hotzones_allSections.pdf` - H&E | IFN-gamma response | IFN-gamma hot zones vs the hot zones of
#   their signature chemokines (CXCL9, CXCL10, CCL5, CCL4).
# * `attraction_<FAMILY>_allSections.pdf` - H&E | cells that make the ligand and cells that receive it |
#   **predicted pull** (ligand field and the direction it pulls) | **observed gathering** (MuSpAn TCM of
#   receivers around ligand sources, minus depth-matched cells).
# * `nests_and_killers_allSections.pdf` - H&E | tumor nests (keratin) | where NK / cytotoxic signal is and is
#   not found, for the RT + PSCA vs PSCA result (stage 06, section 5).
#
# Cells are rasterized once per section at 1 um per pixel and every panel is colored by lookup, so a page
# takes seconds. Colors: ligand / IFN-gamma = magma, receivers = lime, both = violet, other = grey
# (the deck's scheme); hot-zone outlines = cyan.
#
# Usage: `python 07_section_figures.py` (all), or add section names and/or `--only CXCR3`.

# %%
import warnings; warnings.filterwarnings("ignore")
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, shapely, zarr
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.special import k0
from PIL import Image, ImageDraw
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

PROJ = Path("/Users/janzules/Roselab/Spatial/CAR_T"); ZARR = PROJ/"data/zarrFiles/1_C2l_annotations_400"
OUT = PROJ/"results/chemokine_communication"; CACHE, HZ, REC, FLD, MUS, CEN = OUT/"cache", OUT/"hotzones", OUT/"receptors", OUT/"fields", OUT/"muspan", OUT/"census"
FIG = PROJ/"figures/chemokine_communication"; RAS = CACHE/"rasters"; RAS.mkdir(parents=True, exist_ok=True)
AXES = json.load(open(REC/"axes.json")); SIGNATURE = ["Cxcl9", "Cxcl10", "Ccl5", "Ccl4"]
ORDER = ["NoTx", "CyT72", "RTCyT72", "CyPSCA", "RTCyPSCA"]; PRETTY = {"NoTx": "untreated", "CyT72": "TAG72 CAR", "RTCyT72": "RT + TAG72 CAR", "CyPSCA": "PSCA CAR", "RTCyPSCA": "RT + PSCA CAR"}
# ---- deck look ------------------------------------------------------------------------------------
HE_DARK = dict(alpha=.80, brightness=.22, gamma=.88); GLASS, GLASS_MIN = "#141416", 205
COL_OTHER, A_OTHER, COL_RCV, COL_BOTH, COL_ZONE = "#5d6673", .30, "#a3e635", "#a78bfa", "#67e8f9"
GATHER = LinearSegmentedColormap.from_list("gather", ["#7dd3fc", "#2563eb", "#1e2a44", "#1b1b1f", "#4a1d12", "#ea580c", "#fed7aa"])     # blue = fewer receivers than expected, orange = more
PX, H, L_UM, PANEL_W, DPI = 1.0, 5.0, 100.0, 4.6, 230
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "font.family": "DejaVu Sans"})

# %% [markdown]
# ## 1. Raster cache: cell label image and H&E on one 1-um grid

# %%
def make_raster(t):
    f = RAS/f"{t}.npz"
    if f.exists(): return t
    sc = json.loads((ZARR/f"shapes/{t}_cell_boundaries/zarr.json").read_text())["attributes"]["coordinateTransformations"][0]["scale"][0]
    tr = json.loads((ZARR/f"images/{t}_hires_tissue_image/zarr.json").read_text())["attributes"]["ome"]["multiscales"][0]["coordinateTransformations"][0]["transformations"][0]["translation"]
    c = pd.read_parquet(CACHE/"cells.parquet", columns=["tissue", "cell_id", "x_um", "y_um"]); c = c[c.tissue == t]
    g = np.asarray(gpd.read_parquet(ZARR/f"shapes/{t}_cell_boundaries/shapes.parquet").set_index("cell_id").geometry.reindex(c.cell_id).values)
    hull = shapely.convex_hull(g); ctr = shapely.get_coordinates(shapely.centroid(hull)); _, k = shapely.get_coordinates(hull, return_index=True)
    s = shapely.transform(hull, lambda xy: (ctr[k] + (xy - ctr[k]) * .72) * .34)                              # full-res px -> um, 72% size: nucleus-like, dark gaps
    r = .45 * np.sqrt(shapely.area(s) / np.pi); o = shapely.buffer(shapely.buffer(s, -r, quad_segs=4), r, quad_segs=4); bad = shapely.is_empty(o); o[bad] = s[bad]
    x0, y0 = c.x_um.min() - 15, c.y_um.min() - 15; W, Hh = int((c.x_um.max() + 15 - x0) / PX), int((c.y_um.max() + 15 - y0) / PX)
    im = Image.new("I", (W, Hh), 0); dr = ImageDraw.Draw(im)
    for i, p in enumerate(o):
        if p.geom_type != "Polygon": p = max(p.geoms, key=lambda q: q.area)
        dr.polygon(((np.asarray(p.exterior.coords) - [x0, y0]) / PX).ravel().tolist(), fill=i + 1)
    img = np.moveaxis(np.asarray(zarr.open_group(str(ZARR/f"images/{t}_hires_tissue_image"), mode="r")["0"][:]), 0, -1); u = sc / .34
    he = Image.fromarray(img).transform((W, Hh), Image.EXTENT, (x0*u - tr[2], y0*u - tr[1], (x0 + W*PX)*u - tr[2], (y0 + Hh*PX)*u - tr[1]), Image.BICUBIC, fillcolor=(255, 255, 255))
    np.savez_compressed(f, label=np.asarray(im).astype(np.int32), he=np.asarray(he), origin=np.array([x0, y0])); return t

# %% [markdown]
# ## 2. Per-section data and drawing helpers

# %%
class Sec:
    def __init__(s, t):
        s.t = t; ix = np.flatnonzero(pd.read_parquet(CACHE/"cells.parquet", columns=["tissue"]).tissue.to_numpy() == t)
        c = pd.read_parquet(CACHE/"cells.parquet", columns=["x_um", "y_um", "total_umi", "condition", "tumor_loc"]).iloc[ix]
        s.xy, s.U, s.cond, s.loc = c[["x_um", "y_um"]].to_numpy(), c.total_umi.to_numpy(), c.condition.iloc[0], c.tumor_loc.iloc[0]
        z = pd.read_parquet(HZ/"zones.parquet", columns=["zone", "ifng_local"]).iloc[ix]; s.zone, s.ifng = z.zone.to_numpy(), z.ifng_local.to_numpy()
        s.rv = pd.read_parquet(REC/"receivers.parquet").iloc[ix].reset_index(drop=True); s.P = sp.load_npz(CACHE/"panel_counts.npz").tocsr()[ix].tocsc(); s.genes = pd.read_csv(CACHE/"panel_genes.csv").gene.tolist()
        R = np.load(RAS/f"{t}.npz"); s.lab, s.he, s.o = R["label"], R["he"], R["origin"]; s.h, s.w = s.lab.shape
        s.nb = cKDTree(s.xy).query(s.xy, 26, workers=1)[1]; Z = gpd.read_parquet(HZ/"zone_polygons.parquet"); s.zp = list(Z[Z.tissue == t].geometry)
        x = np.clip(s.he.astype(np.float32) / 255 * HE_DARK["brightness"], 0, 1) ** HE_DARK["gamma"]; x = HE_DARK["alpha"] * x + (1 - HE_DARK["alpha"])
        g = gaussian_filter(np.clip((s.he.min(2).astype(np.float32) - GLASS_MIN) / 25, 0, 1), 1.0)[..., None]; s.dark = x * (1 - g) + np.asarray(to_rgb(GLASS), np.float32) * g
    def count(s, gl): return np.asarray(s.P[:, [s.genes.index(g) for g in gl]].sum(1)).ravel()
    def local_rate(s, gl, k=10): n = s.nb[:, :k+1]; c = s.count(gl); return 1e4 * c[n].sum(1) / np.maximum(s.U[n].sum(1), 1)     # UMIs per 10k in the ~20-um neighborhood
    def paint(s, rgb, alpha):
        """Color cells by lookup. rgb (n, 3), alpha (n,) -> image on the darkened H&E."""
        a = np.r_[0, alpha].astype(np.float32)[s.lab][..., None]; return s.dark * (1 - a) + np.vstack([[0, 0, 0], rgb]).astype(np.float32)[s.lab] * a
    def xyp(s, xy): return (np.asarray(xy) - s.o) / PX

def small(im, px):
    """Area-averaged reduction to the panel's final pixel width: anti-aliased cells."""
    a = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8) if im.dtype != np.uint8 else im); return np.asarray(a.resize((px, round(a.height * px / a.width)), Image.LANCZOS if im.dtype == np.uint8 else Image.BOX))

def page(s, n, top=.78, bottom=1.02, gap=.22, side=.15):
    fw = n * PANEL_W + (n - 1) * gap + 2 * side; fh = PANEL_W * s.h / s.w + top + bottom; fig, ax = plt.subplots(1, n, figsize=(fw, fh))
    fig.subplots_adjust(left=side / fw, right=1 - side / fw, bottom=bottom / fh, top=1 - top / fh, wspace=gap / PANEL_W); return fig, ax

def show(s, ax, im, title, dark=True):
    ax.imshow(small(im, int(PANEL_W * DPI)), extent=(0, s.w, s.h, 0), interpolation="none"); ax.set(xlim=(0, s.w), ylim=(s.h, 0), xticks=[], yticks=[]); ax.set_title(title, pad=5)
    for q in ax.spines.values(): q.set_visible(False)
    b = 500 / PX; x1, y1 = s.w - .03 * s.w, s.h - .035 * s.h; ax.add_patch(plt.Rectangle((x1 - b - .02*s.w, y1 - .052*s.w), b + .04*s.w, .07*s.w, fc="white", alpha=.82, ec="none", zorder=8))
    ax.plot([x1 - b, x1], [y1, y1], color="#0b0b0b", lw=2, zorder=9, solid_capstyle="butt"); ax.text(x1 - b/2, y1 - .008*s.w, "500 µm", ha="center", va="bottom", fontsize=7.5, color="#0b0b0b", zorder=9)

def outlines(s, ax, lw=1.0, color=COL_ZONE):
    for p in s.zp:
        q = s.xyp(p.exterior.coords); ax.plot(*q.T, color="#0b0b0b", lw=lw + 1.2, alpha=.7, zorder=5); ax.plot(*q.T, color=color, lw=lw, zorder=6)

def dots(s, ax, m, color, d_um=20):
    """Sparse receivers (a few % of cells) as fixed-size dots; a 7-um cell would be under 2 pixels."""
    q = s.xyp(s.xy[m]); ax.add_collection(mpl.collections.EllipseCollection([d_um/PX]*len(q), [d_um/PX]*len(q), [0]*len(q), units="xy", offsets=q, offset_transform=ax.transData, facecolors=color, edgecolors="#0b0b0b", linewidths=.25, zorder=4))

def cbar(fig, ax, cmap, norm, label, rect=(.08, -.055, .84, .028), **kw):
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax.inset_axes(rect), orientation="horizontal", **kw); cb.set_label(label, fontsize=8.5); cb.ax.tick_params(labelsize=7.5, length=2); cb.outline.set_linewidth(.5); return cb

def site(s): return f"tumor {s.loc}" + (" (irradiated)" if s.loc == "1" else " (abscopal)") * s.cond.startswith("RT")

def finish(fig, s, title, path):
    fh = fig.get_figheight(); fig.text(.5, 1 - .10 / fh, f"{s.t} · {PRETTY[s.cond]}, {site(s)} · {len(s.U):,} cells", ha="center", va="top", fontsize=12.5); fig.text(.5, 1 - .34 / fh, title, ha="center", va="top", fontsize=9.5, color="#444")
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".tmp.png"); fig.savefig(tmp, dpi=DPI, facecolor="white"); plt.close(fig); Image.open(tmp).convert("RGB").save(path, quality=92, dpi=(DPI, DPI)); tmp.unlink()

# %% [markdown]
# ## 3. Pages

# %%
def magma_cells(v, vmax, gamma=1.0): return mpl.colormaps["magma"](np.clip(v / vmax, 0, 1) ** gamma)[:, :3]
rgb_of = lambda mask_colors, n: np.select([m[:, None] for m, _ in mask_colors], [np.tile(to_rgb(c), (n, 1)) if isinstance(c, str) else c for _, c in mask_colors], np.tile(to_rgb(COL_OTHER), (n, 1)))

def gistar_top(s, v, k=25, q=.05):
    lu = np.log10(np.maximum(s.U, 1)); a, b = np.polyfit(lu, v, 1); y = v - (a * lu + b); z = y[s.nb[:, :k+1]].sum(1); return z >= np.quantile(z, 1 - q)

def page_hotzones(s, SC):
    n = len(s.U); fig, ax = page(s, 3); show(s, ax[0], s.he, "H&E")
    hi = s.ifng > .02; show(s, ax[1], s.paint(rgb_of([(hi, magma_cells(s.ifng, SC["ifng"]))], n), np.where(hi, .96, A_OTHER)), "IFN-γ response"); outlines(s, ax[1], .8)
    cbar(fig, ax[1], "magma", Normalize(0, SC["ifng"]), "Hallmark IFN-γ response, chemokine genes removed\n(module score, 25-cell neighborhood; same scale every page)", extend="max")
    ch = gistar_top(s, np.log1p(1e4 * s.count(SIGNATURE) / np.maximum(s.U, 1))); both = s.zone & ch; a, b = s.zone & ~ch, ch & ~s.zone
    show(s, ax[2], s.paint(rgb_of([(both, COL_BOTH), (a, mpl.colormaps["magma"](.65)[:3] * np.ones((n, 3))), (b, COL_RCV)], n), np.where(s.zone | ch, .97, A_OTHER)), "Hot zones: IFN-γ and CXCL9 / CXCL10 / CCL5 / CCL4")
    ax[2].legend(handles=[Patch(color=mpl.colormaps["magma"](.65), label=f"IFN-γ hot zone only ({a.sum():,} cells)"), Patch(color=COL_RCV, label=f"chemokine hot zone only ({b.sum():,})"), Patch(color=COL_BOTH, label=f"both ({both.sum():,}; {both.mean()/.0025:.0f}x chance)")],
                 loc="upper center", bbox_to_anchor=(.5, -.012), frameon=False, fontsize=8.5, title="Gi* hot zone = top 5% of cells in the section", title_fontsize=8.5)
    finish(fig, s, "IFN-γ hot zones (cyan outline) and where their signature chemokines are concentrated", FIG/"IFNg_hotzones"/f"{s.t}.jpg")

def kernel():
    m = int(np.ceil(6 * L_UM / H)); g = np.arange(-m, m + 1) * H; r = np.hypot(*np.meshgrid(g, g)); a = H / np.sqrt(np.pi)
    with np.errstate(divide="ignore"): K = k0(r / L_UM)
    K[m, m] = -np.log(a / (2 * L_UM)) - .0772; return K / (2 * np.pi * L_UM**2)

def field(s, ax_):
    c = s.count(AXES[ax_]["ligands"]); v = np.where(s.U >= 50, 1e4 * c / np.maximum(s.U, 1), 0); v = np.minimum(v, np.quantile(v[v > 0], .995)) if (v > 0).sum() > 20 else v
    ij = np.floor((s.xy - s.o) / H).astype(int); sh = (int(s.h * PX / H) + 2, int(s.w * PX / H) + 2); G = np.zeros(sh); np.add.at(G, (ij[:, 1], ij[:, 0]), v); F = 1e4 * fftconvolve(G, kernel(), mode="same"); return np.maximum(F, 0), F[ij[:, 1], ij[:, 0]]

def numbers():
    f = pd.read_csv(FLD/"section_metrics.csv"); r = pd.read_csv(REC/"receiver_zone_enrichment.csv")
    return dict(field=f[(f.L == 100) & (f.kd_mult == 1)].set_index(["tissue", "axis"]), rcv={(a, b): c for a, b, c in zip(r.tissue, r.population, r.log2_enrich)})
NUM = numbers()

def page_attraction(s, ax_, SC):
    d = AXES[ax_]; rname = d["receivers"].replace("Ccr", "CCR").replace("Cxcr", "CXCR"); n = len(s.U); lig = s.count(d["ligands"]) > 0; rc = s.rv[d["receivers"]].to_numpy(); lr = s.local_rate(d["ligands"]); vm = SC[ax_]["rate"]; names = " + ".join(g.upper() for g in d["ligands"]); fig, ax = page(s, 4, bottom=1.12)
    show(s, ax[0], s.he, "H&E")
    on = lr > .06 * vm; both = rc & lig; rare = np.bool_(rc.mean() < .05 or d["tier"] == "carrier"); cols = [(both & ~rare, COL_BOTH), (rc & ~rare, COL_RCV), (on, magma_cells(lr, vm, .7))]
    show(s, ax[1], s.paint(rgb_of(cols, n), np.where((rc & ~rare) | on, .97, A_OTHER)), "Who makes it, who receives it"); outlines(s, ax[1], .8)
    if rare: dots(s, ax[1], rc, COL_RCV, 20 if rc.mean() < .05 else 14)
    cbar(fig, ax[1], "magma", mpl.colors.PowerNorm(.7, 0, vm), f"{names}\n(UMIs per 10k, ~20 µm around each cell)", rect=(.0, -.055, .47, .028), extend="max")
    hd = [Patch(color=COL_RCV, label=f"{rname} ({int(rc.sum()):,})" + (", drawn enlarged" if rare else ""))] + ([] if rare else [Patch(color=COL_BOTH, label=f"… with ligand in the same cell ({int(both.sum()):,})")])
    ax[1].legend(handles=hd + [Line2D([], [], color=COL_ZONE, lw=1.6, label="IFN-γ hot zone")], loc="upper left", bbox_to_anchor=(.5, -.012), frameon=False, fontsize=8)
    # predicted pull: cells colored by the ligand field; arrows = direction and strength of the occupancy gradient
    F, at = field(s, ax_); vf = SC[ax_]["field"]; show(s, ax[2], s.paint(magma_cells(at, vf, .8), np.full(n, .96)), "Predicted pull"); outlines(s, ax[2], .8)
    Fs = gaussian_filter(F, 20 / H); occ = Fs / (Fs + SC[ax_]["kd"]); gy, gx = np.gradient(occ, H); gx, gy = gx * 1000, gy * 1000                # % occupancy difference across a 10-um cell
    st = max(110, s.w * PX / 34); X, Y = np.meshgrid(np.arange(st/2, s.w * PX, st), np.arange(st/2, s.h * PX, st)); ij = (np.minimum(Y / H, F.shape[0]-1), np.minimum(X / H, F.shape[1]-1))
    u, v = map_coordinates(gx, ij, order=1), map_coordinates(gy, ij, order=1); m = np.hypot(u, v); tissue = map_coordinates(gaussian_filter((s.lab > 0).astype(np.float32), 20)[::5, ::5], (np.minimum(Y/5, s.h//5 - 1), np.minimum(X/5, s.w//5 - 1)), order=1) > .5
    ok = tissue & (m >= .15); ln = st * .92 * np.sqrt(np.clip(m / 1.5, 0, 1)); q = dict(angles="xy", scale_units="xy", scale=1, pivot="mid", headwidth=4.2, headlength=4.6, headaxislength=4.0)
    ax[2].quiver(X[ok]/PX, Y[ok]/PX, (u/m*ln)[ok]/PX, (v/m*ln)[ok]/PX, color="#0b0b0b", width=.0052, alpha=.75, zorder=6.5, **q); ax[2].quiver(X[ok]/PX, Y[ok]/PX, (u/m*ln)[ok]/PX, (v/m*ln)[ok]/PX, color="white", width=.0030, zorder=7, **q)
    cbar(fig, ax[2], "magma", mpl.colors.PowerNorm(.8, 0, vf), f"modeled {' / '.join(g.upper() for g in d['ligands'][:3])}{' …' if len(d['ligands']) > 3 else ''} concentration (a.u., same scale every page)\narrows: direction a receiver is pulled; longer = stronger", extend="max", ticks=[0, vf/2, vf], format=lambda x, _: f"{x/vf:.1f}")
    M = NUM["field"].loc[(s.t, ax_)]; e = NUM["rcv"].get((s.t, d["receivers"])); fam = "/".join(g.upper() for g in d["ligands"][:2]) + (" …" if len(d["ligands"]) > 2 else "")
    txt = [f"Hot zones (5% of cells) make {100*M.emission_share:.0f}% of the {fam}", f"Pull on nearby receivers points at the hot zone: {M.cos_to_zone:+.2f}" if np.isfinite(M.cos_to_zone) else "Too few receivers near the hot zones to score the pull", "   (+1 = straight at it, 0 = no direction)",
           f"{rname} inside hot zones: {2**e:.1f}x depth-matched cells" if e is not None and np.isfinite(e) else f"Too few {rname} to count in hot zones"]
    ax[0].text(0, -.03, "This section", transform=ax[0].transAxes, va="top", fontsize=8.8, weight="bold", color="#222"); ax[0].text(0, -.03 - .19 / (PANEL_W * s.h / s.w), "\n".join(txt), transform=ax[0].transAxes, va="top", fontsize=8.4, color="#222", linespacing=1.45)
    # observed gathering: MuSpAn TCM, receivers minus depth-matched controls
    d3 = tcm_diff(s.t, ax_)
    if d3 is not None:
        D, o, st3 = d3; jx, jy = ((s.xy - o) / st3).astype(int).T; val = D[np.clip(jy, 0, D.shape[0]-1), np.clip(jx, 0, D.shape[1]-1)]; k = np.isfinite(val); vg = SC[ax_]["gather"]; ng = Normalize(-vg, vg)
        show(s, ax[3], s.paint(np.where(k[:, None], GATHER(ng(np.nan_to_num(val)))[:, :3], np.array(to_rgb(COL_OTHER))), np.where(k, .96, A_OTHER)), "Observed gathering"); outlines(s, ax[3], .8)
        cb = cbar(fig, ax[3], GATHER, ng, f"{rname} within 100 µm of the ligand's sources,\ncompared with depth-matched cells (MuSpAn TCM; grey = no source nearby)", extend="both", ticks=[-.8*vg, 0, .8*vg]); cb.set_ticklabels(["fewer", "same", "more"])
    else: show(s, ax[3], s.dark, "Observed gathering"); ax[3].text(.5, .5, f"too few {rname}\nor ligand sources", transform=ax[3].transAxes, ha="center", color="white", fontsize=11)
    finish(fig, s, f"{ax_} family: {names}  →  {rname}" + (f" (carry {d['receptor'].upper()}, which is too sparse to map directly)" if d["tier"] == "carrier" else ""), FIG/f"attraction_{ax_}"/f"{s.t}.jpg")

KILL = ["Ncr1", "Klrk1", "Nkg7", "Prf1", "Gzma", "Gzmb"]; COL_NEST = "#f1605d"

def page_nests(s, SC):
    n = len(s.U); fig, ax = page(s, 3); show(s, ax[0], s.he, "H&E"); ker, kil = s.local_rate(["Krt8", "Krt18"], 25), s.local_rate(KILL, 25); nest, on = ker >= 1, kil >= SC["kill"]
    show(s, ax[1], s.paint(rgb_of([(nest, magma_cells(ker, SC["keratin"], .8))], n), np.where(nest, .96, A_OTHER)), "Tumor nests"); outlines(s, ax[1], .9)
    cbar(fig, ax[1], "magma", mpl.colors.PowerNorm(.8, 0, SC["keratin"]), "KRT8 + KRT18, UMIs per 10k in the 25-cell neighborhood\n(nest = at least 1; grey = below; same scale every page)", extend="max")
    a, b, c = nest & ~on, nest & on, on & ~nest; show(s, ax[2], s.paint(rgb_of([(b, COL_BOTH), (c, COL_RCV), (a, COL_NEST)], n), np.where(on | nest, .95, A_OTHER)), "NK / cytotoxic signal in and around the nests"); outlines(s, ax[2], .9)
    ax[2].legend(handles=[Patch(color=COL_NEST, label=f"nest without NK / cytotoxic signal ({100*a.sum()/max(nest.sum(),1):.0f}% of nest cells)"), Patch(color=COL_BOTH, label=f"nest with it ({100*b.sum()/max(nest.sum(),1):.0f}%)"), Patch(color=COL_RCV, label=f"NK / cytotoxic signal outside nests ({c.sum():,} cells)"), Line2D([], [], color=COL_ZONE, lw=1.6, label="IFN-γ hot zone")],
                 loc="upper center", bbox_to_anchor=(.5, -.012), frameon=False, fontsize=8.5, title="Ncr1, Klrk1, Nkg7, Prf1, Gzma, Gzmb; one fixed cut for every page", title_fontsize=8.5)
    finish(fig, s, "Tumor nests and the NK / cytotoxic signal", FIG/"nests_and_killers"/f"{s.t}.jpg"); return dict(tissue=s.t, condition=s.cond, tumor_loc=s.loc, nest_pct_of_cells=100 * nest.mean(), nest_without_nk_signal_pct=100 * a.sum() / max(nest.sum(), 1))

# %% [markdown]
# ## 4. Fixed color scales, then render

# %%
def tcm_diff(t, ax_):
    """MuSpAn TCM of receivers minus depth-matched controls, at every cell (nan where no ligand source is near)."""
    f = MUS/"tcm"/f"{t}__{ax_}.npz"
    if not f.exists(): return None
    N = np.load(f); return N["receivers"].astype(np.float32) - N["controls"].astype(np.float32), N["origin"], float(N["step"])

def scale_one(t):
    s = Sec(t); return dict(ifng=np.quantile(s.ifng, [.98]), kill=np.quantile(s.local_rate(KILL, 25), np.linspace(0, 1, 201)), keratin=np.quantile(s.local_rate(['Krt8', 'Krt18'], 25), np.linspace(0, 1, 201)), **{ax_: (np.quantile(s.local_rate(AXES[ax_]["ligands"]), np.linspace(0, 1, 201)), np.quantile(field(s, ax_)[1], np.linspace(0, 1, 201))) for ax_ in AXES}, gather={ax_: (np.quantile(np.abs(d[0][np.isfinite(d[0])]), np.linspace(0, 1, 201)) if (d := tcm_diff(t, ax_)) is not None else None) for ax_ in AXES})

def render(a):
    t, what, SC = a; s = Sec(t); st = None
    for w in what:
        if w == "nests_and_killers": st = page_nests(s, SC)
        else: page_hotzones(s, SC) if w == "IFNg_hotzones" else page_attraction(s, w, SC)
    return t, st

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tissues", nargs="*"); ap.add_argument("--only", nargs="*"); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    D = pd.read_csv(CACHE/"design.csv", dtype={"tumor_loc": str}); D["o"] = D.condition.map(ORDER.index); D = D.sort_values(["o", "tumor_loc", "tissue"]); ALL = D.tissue.tolist(); T = a.tissues or ALL; what = a.only or ["IFNg_hotzones", "nests_and_killers", *AXES]; t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(make_raster, ALL)); print(f"rasters {time.time()-t0:.0f}s", flush=True); fs = CACHE/"figure_scales.json"
        if not fs.exists():
            R = list(ex.map(scale_one, D[D.condition != "NoTx"].tissue)); kd = json.load(open(FLD/"kd.json"))["100.0"]; pool = lambda ax_, j, q: float(np.quantile(np.concatenate([r[ax_][j] for r in R]), q))    # treated sections weighted equally
            pool1 = lambda k_, q: float(np.quantile(np.concatenate([r[k_] for r in R]), q)); json.dump(dict(ifng=float(np.median([r["ifng"][0] for r in R])), kill=pool1("kill", .75), keratin=pool1("keratin", .97), **{ax_: dict(rate=pool(ax_, 0, .97), field=pool(ax_, 1, .99), kd=kd[ax_], gather=float(np.quantile(np.concatenate([r["gather"][ax_] for r in R if r["gather"][ax_] is not None]), .92))) for ax_ in AXES}), open(fs, "w"), indent=1); print(f"scales {time.time()-t0:.0f}s", flush=True)
        SC = json.load(open(fs))
        ST = []
        for k, f in enumerate(as_completed([ex.submit(render, (t, what, SC)) for t in T]), 1): ST.append(f.result()[1]); print(f"  {k}/{len(T)} {f.result()[0]} {time.time()-t0:.0f}s", flush=True)
        ST = [x for x in ST if x]
        if len(ST) == len(ALL): pd.DataFrame(ST).sort_values(["tumor_loc", "condition", "tissue"]).to_csv(OUT/"rt_effect/nest_map_percentages.csv", index=False)
    if not a.tissues:
        for w in what:
            d = FIG/(w if w not in AXES else f"attraction_{w}"); P = [Image.open(d/f"{t}.jpg").convert("RGB") for t in ALL if (d/f"{t}.jpg").exists()]; P[0].save(FIG/f"{d.name}_allSections.pdf", save_all=True, append_images=P[1:], resolution=DPI, quality=88); print(f"wrote {d.name}_allSections.pdf ({len(P)} pages)", flush=True)
