# %% [markdown]
# # 05 - Figures
#
# **No H&E underlay.** The zarr images carry only a translation into a `downscale_to_hires`
# space, with no usable scale, and spaceranger's `scalefactors_json.json` is not on disk. Solving
# for the scale from the tissue outline gave inconsistent x and y factors across sections - the
# same hires-scale ambiguity recorded in `rtAdvantage/04`. A misregistered H&E would put hot
# zones on histology they do not belong to, which is worse than no background. Give me the
# spaceranger scalefactors and the underlay is a two-line change.

# %%
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.backends.backend_pdf import PdfPages

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, HOT, FIG = OUT/"qc", OUT/"hotspots", OUT/"figures"
FIG.mkdir(parents=True, exist_ok=True)
K_PRIM = 25

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.6,
                     "savefig.facecolor": "white", "figure.facecolor": "white"})
CMAP = "RdBu_r"
ARM_COL = {"NoTx": "#8d8d8d", "CyPSCA": "#1f77b4", "CyT72": "#17becf",
           "RTCyPSCA": "#d62728", "RTCyT72": "#ff7f0e"}
ARM_LAB = {"NoTx": "NoTx", "CyPSCA": "PSCA", "CyT72": "TAG72",
           "RTCyPSCA": "RT+PSCA", "RTCyT72": "RT+TAG72"}

MAN = pd.read_csv(QC/"sample_manifest.csv", dtype={"tumor_loc": str, "replicate_num": str})
Z = pd.read_parquet(HOT/f"gistar_z_k{K_PRIM}.parquet")
SUM = pd.read_csv(HOT/"hotzone_summary.csv")
FIELDS = [c[3:] for c in Z.columns if c.startswith("z__")]
# same zone definition as stage 04: top 5% of Gi* z within section, so the two zones in the
# overlay are the same size and their intersection is interpretable
for f in FIELDS:
    Z[f"ztop__{f}"] = Z[f"z__{f}"] >= Z.groupby("tissue")[f"z__{f}"].transform(lambda v: v.quantile(0.95))
ORDER = (MAN.sort_values(["condition", "tumor_loc", "replicate_num"]).tissue.tolist())
NICE = {"ADENOd_consensus": "adenosine consensus (depth-reg.)",
        "ADENOd_any": "adenosine any (depth-reg.)",
        "g_Nt5e": "CD73 (Nt5e)", "g_Entpd1": "CD39 (Entpd1)", "g_Cd38": "CD38",
        "g_Enpp1": "CD203a (Enpp1)", "g_Adora2a": "A2A (Adora2a)", "g_Adora2b": "A2B (Adora2b)",
        "MHCII_custom": "MHC-II (single-cell panel)", "MHCII_msigdb": "MHC-II (REACTOME)",
        "Cytotoxic_custom": "Cytotoxic (single-cell panel)",
        "Cytotoxic_msigdb": "Cytotoxic (GOBP T cell)", "cAMP_response": "cAMP response (GOBP)",
        "GalphaS": "G-alpha-s signaling (REACTOME)", "PGE2_response": "PGE2 response (GOBP)",
        "IFNg_custom": "IFN-g (single-cell panel)", "IFNg_msigdb": "IFN-g (HALLMARK)",
        "SPP1_TREM2_custom": "SPP1/TREM2", "depth_log10umi": "sequencing depth (control)",
        "ADENO_consensus": "adenosine consensus zone"}
nice = lambda f: NICE.get(f, f).replace("__dreg", "") + (" [depth-regressed]" if f.endswith("__dreg") else "")

# %% [markdown]
# ## 1. Gi* z maps - one page per field, all 32 sections

# %%
def zmap_page(field, axes, vmax=4.0):
    col = f"z__{field}"
    for ax, tis in zip(axes, ORDER):
        d = Z[Z.tissue == tis]
        if not len(d): ax.axis("off"); continue
        s = SUM[(SUM.k == K_PRIM) & (SUM.field == field) & (SUM.tissue == tis)]
        x, y, z = d.x_um.to_numpy(), d.y_um.to_numpy(), d[col].to_numpy()
        o = np.argsort(np.abs(z))                       # strong values drawn last
        ax.scatter(x[o], y[o], c=z[o], cmap=CMAP, s=0.5, lw=0, rasterized=True,
                   norm=TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax))
        # square, padded window so every panel fills its cell the same way
        cx, cy = (x.min()+x.max())/2, (y.min()+y.max())/2
        h = max(np.ptp(x), np.ptp(y))/2 * 1.06
        ax.set_xlim(cx-h, cx+h); ax.set_ylim(cy+h, cy-h)      # y inverted
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        cond = MAN.loc[MAN.tissue == tis, "condition"].iloc[0]
        site = MAN.loc[MAN.tissue == tis, "tumor_loc"].iloc[0]
        stat = (f"hot {100*s.frac_hot.iloc[0]:.1f}%   cold {100*s.frac_cold.iloc[0]:.1f}%   "
                f"max z {z.max():.1f}") if len(s) else f"max z {z.max():.1f}"
        ax.set_title(f"{ARM_LAB.get(cond, cond)}  Tu{site}", fontsize=8.5,
                     color=ARM_COL.get(cond, "k"), pad=11)
        ax.text(0.5, 1.012, tis, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=5.6, color="#999")
        ax.text(0.5, -0.025, stat, transform=ax.transAxes, ha="center", va="top",
                fontsize=5.6, color="#666")
    for ax in axes[len(ORDER):]: ax.axis("off")


MAP_FIELDS = [f for f in ["g_Nt5e", "g_Entpd1", "g_Cd38", "g_Enpp1", "g_Adora2a", "g_Adora2b",
                          "ADENO_consensus", "MHCII_custom", "MHCII_msigdb", "Cytotoxic_custom",
                          "Cytotoxic_msigdb", "cAMP_response", "GalphaS", "PGE2_response",
                          "IFNg_custom", "SPP1_TREM2_custom", "depth_log10umi"] if f in FIELDS]

with PdfPages(FIG/"F05_gistar_zmaps.pdf") as pdf:
    for f in MAP_FIELDS:
        fig, axs = plt.subplots(4, 8, figsize=(21, 12.4))
        fig.subplots_adjust(hspace=0.30, wspace=0.06)
        zmap_page(f, axs.ravel())
        fig.suptitle(f"Gi* z  -  {nice(f)}", fontsize=15, color="#c0392b", y=0.985, weight="bold")
        fig.text(0.5, 0.955, f"segmented cells, k={K_PRIM} nearest neighbors, within section"
                             "   |   red = hot, blue = cold, FDR 5% on the permutation null",
                 ha="center", fontsize=9, color="#666")
        sm = plt.cm.ScalarMappable(cmap=CMAP, norm=TwoSlopeNorm(vcenter=0, vmin=-4, vmax=4))
        cb = fig.colorbar(sm, ax=axs, fraction=0.012, pad=0.012)
        cb.set_label("Gi* z", fontsize=9)
        pdf.savefig(fig, dpi=165, bbox_inches="tight"); plt.close(fig)
        print(f"  page: {f}", flush=True)
print(f"wrote {FIG/'F05_gistar_zmaps.pdf'}", flush=True)

# the four adenosine enzymes on one page, for the relay question
fig, axs = plt.subplots(4, 8, figsize=(21, 12.4))
fig.subplots_adjust(hspace=0.30, wspace=0.06)
zmap_page("ADENO_consensus" if "ADENO_consensus" in FIELDS else "g_Nt5e", axs.ravel())
fig.suptitle("Gi* z  -  CD73 (Nt5e)", fontsize=15, color="#c0392b", y=0.985, weight="bold")
fig.savefig(FIG/"F05_zmap_Nt5e.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# %% [markdown]
# ## 2. Zone overlay - adenosine vs cytotoxic vs MHC-II, one representative section per arm

# %%
reps = (MAN.sort_values("n_cells", ascending=False).groupby(["condition", "tumor_loc"])
        .head(1).sort_values(["condition", "tumor_loc"]))
PAL = {"adeno": "#e4572e", "cyto": "#2e86ab", "both": "#6a1b9a", "none": "#e8e8e8"}
fig, axs = plt.subplots(2, 5, figsize=(19, 8.4))
for ax, (_, r) in zip(axs.ravel(), reps.iterrows()):
    d = Z[Z.tissue == r.tissue]
    a = d["ztop__g_Nt5e"].to_numpy()
    c = d["ztop__Cytotoxic_custom"].to_numpy() if "ztop__Cytotoxic_custom" in d else np.zeros(len(d), bool)
    col = np.where(a & c, PAL["both"], np.where(a, PAL["adeno"], np.where(c, PAL["cyto"], PAL["none"])))
    o = np.argsort((a | c).astype(int))
    xx, yy = d.x_um.to_numpy(), d.y_um.to_numpy()
    ax.scatter(xx[o], yy[o], c=col[o], s=0.5, lw=0, rasterized=True)
    cx, cy = (xx.min()+xx.max())/2, (yy.min()+yy.max())/2
    hh = max(np.ptp(xx), np.ptp(yy))/2 * 1.06
    ax.set_xlim(cx-hh, cx+hh); ax.set_ylim(cy+hh, cy-hh)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(f"{ARM_LAB.get(r.condition, r.condition)}  Tu{r.tumor_loc}",
                 fontsize=10, color=ARM_COL.get(r.condition, "k"))
    jac = (a & c).sum()/max((a | c).sum(), 1)
    ax.text(0.5, -0.025, f"overlap {100*(a&c).mean():.2f}% of cells    Jaccard {jac:.3f} "
                         f"(chance {0.05*0.05/(2*0.05-0.05*0.05):.3f})",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.6, color="#666")
for ax in axs.ravel()[len(reps):]: ax.axis("off")
h = [plt.Line2D([], [], marker="o", ls="", color=PAL[k], label=l, ms=7)
     for k, l in [("adeno", "CD73 hot"), ("cyto", "cytotoxic hot"), ("both", "both")]]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=10)
fig.suptitle("Where the adenosine zone and the cytotoxic zone fall", fontsize=15,
             color="#c0392b", weight="bold", y=0.99)
fig.text(0.5, 0.955, f"top 5% of Gi* z within each section, k={K_PRIM}  |  equal-size zones, so "
                     f"the intersection is interpretable  |  largest section of each arm x site",
         ha="center", fontsize=9, color="#666")
fig.tight_layout(rect=[0, 0.04, 1, 0.945])
fig.savefig(FIG/"F05_zone_overlay.png", dpi=170, bbox_inches="tight")
fig.savefig(FIG/"F05_zone_overlay.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote F05_zone_overlay", flush=True)

# %% [markdown]
# ## 3. Distance gradient

# %%
GRAD = pd.read_csv(HOT/"distance_gradient.csv")
# the depth-regressed consensus zone is the one to show: the uncorrected adenosine zone overlaps
# the sequencing-depth hot zone (log2 OR ~2.5), and single genes get no control-gene subtraction
ZPICK = next((z for z in ["ADENOd_consensus", "ADENO_consensus", "g_Nt5e__dreg", "g_Nt5e"]
              if ((GRAD.k == K_PRIM) & (GRAD.zone == z)).any()), "g_Nt5e")
g = GRAD[(GRAD.k == K_PRIM) & (GRAD.zone == ZPICK)]
print(f"gradient figure uses zone: {ZPICK}", flush=True)
ROWS = [c for c in ["Cytotoxic_custom", "Cytotoxic_msigdb", "MHCII_custom", "cAMP_response",
                    "PGE2_response", "IFNg_custom", "pct_CD8_T", "pct_NK", "pct_Treg",
                    "pct_M2_like_Mac"] if c in g.columns]
BL = ["in zone", "10-25", "25-50", "50-100", "100-200", "200-400", ">400"]
fig, axs = plt.subplots(2, 5, figsize=(21, 8), sharex=True)
for ax, r in zip(axs.ravel(), ROWS):
    for cond, sub in g.groupby("condition"):
        m = sub.groupby("bin_i")[r].mean().reindex(range(len(BL)))
        se = sub.groupby("bin_i")[r].sem().reindex(range(len(BL)))
        ax.plot(m.index, m.values, "-o", ms=3.4, lw=1.5, color=ARM_COL.get(cond, "k"),
                label=ARM_LAB.get(cond, cond))
        ax.fill_between(m.index, m-se, m+se, color=ARM_COL.get(cond, "k"), alpha=0.13, lw=0)
    ax.set_title(nice(r) if r in NICE else r.replace("pct_", "% "), fontsize=10)
    ax.set_xticks(range(len(BL))); ax.set_xticklabels(BL, rotation=45, ha="right", fontsize=7.5)
    ax.grid(alpha=0.18, lw=0.5); ax.tick_params(labelsize=8)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for ax in axs.ravel()[len(ROWS):]: ax.axis("off")
axs.ravel()[0].legend(frameon=False, fontsize=8)
fig.suptitle("Readouts as a function of distance from the adenosine hot zone", fontsize=15,
             color="#c0392b", weight="bold", y=0.995)
fig.text(0.5, 0.957, f"zone = {ZPICK} (top 5% of Gi* z, k={K_PRIM})  |  distance from each cell "
                     "to the nearest zone cell in its own section  |  mean over sections, "
                     "shaded = SEM", ha="center", fontsize=8.8, color="#666")
fig.text(0.5, 0.937, "the >400 um bin is a different tissue compartment (few sections "
                     "contribute, wide intervals) and should not be over-read",
         ha="center", fontsize=8, color="#999", style="italic")
fig.supxlabel("distance to nearest adenosine-hot cell (um)", fontsize=10, y=-0.01)
fig.tight_layout(rect=[0, 0, 1, 0.945])
fig.savefig(FIG/"F05_distance_gradient.png", dpi=170, bbox_inches="tight")
fig.savefig(FIG/"F05_distance_gradient.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote F05_distance_gradient", flush=True)

# %% [markdown]
# ## 4. Cell-type composition of each zone

# %%
COMP = pd.read_csv(HOT/"zone_composition.csv")
cc = COMP[COMP.k == K_PRIM]
piv = cc.groupby(["zone", "cell_type"]).log2_or.median().unstack()
# uncorrected and depth-regressed zones shown together. The depth row is the control: anything
# that looks like it is reading sequencing depth, not biology.
zorder = [z for z in ["g_Nt5e", "g_Nt5e__dreg", "g_Entpd1", "g_Entpd1__dreg",
                      "g_Cd38", "g_Cd38__dreg", "g_Enpp1", "g_Enpp1__dreg",
                      "ADENO_consensus", "ADENOd_consensus", "ADENO_any", "ADENOd_any",
                      "Cytotoxic_custom", "MHCII_custom", "cAMP_response", "depth_log10umi"]
          if z in piv.index]
piv = piv.loc[zorder]
fig, ax = plt.subplots(figsize=(1.0+0.78*piv.shape[1], 0.56*piv.shape[0]+2.2))
v = np.nanmax(np.abs(piv.values))
im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([nice(z) for z in piv.index], fontsize=9)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        val = piv.values[i, j]
        if np.isfinite(val):
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(val) > v*0.55 else "#333")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.012); cb.set_label("median log2 OR", fontsize=9)
ax.set_title("Which cell types sit inside each hot zone", fontsize=13, color="#c0392b",
             weight="bold", pad=22)
ax.text(0.5, 1.012, f"log2 odds ratio, inside zone vs rest of the same section  |  k={K_PRIM}, "
                    "median over 32 sections  |  bottom row is the sequencing-depth control",
        transform=ax.transAxes, ha="center", fontsize=8.5, color="#666")
fig.tight_layout()
fig.savefig(FIG/"F05_zone_composition.png", dpi=170, bbox_inches="tight")
fig.savefig(FIG/"F05_zone_composition.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote F05_zone_composition", flush=True)

# %% [markdown]
# ## 5. Depth bake-off

# %%
BK = pd.read_csv(HOT/"depth_bakeoff.csv")
b = BK[BK.k == K_PRIM].groupby("field")[["jaccard_raw_vs_dreg", "jacc_raw_vs_depth",
                                         "jacc_dreg_vs_depth", "frac_hot_raw",
                                         "frac_hot_dreg"]].median().sort_values("jaccard_raw_vs_dreg")
fig, axs = plt.subplots(1, 2, figsize=(15.5, 0.42*len(b)+3.0))
y = np.arange(len(b))
axs[0].barh(y, b.jaccard_raw_vs_dreg, color="#4c72b0", height=0.62)
axs[0].set_yticks(y); axs[0].set_yticklabels([nice(f) for f in b.index], fontsize=8.5)
axs[0].set_xlabel("Jaccard, uncorrected vs depth-regressed hot zone", fontsize=9.5)
axs[0].axvline(0.5, color="#999", ls="--", lw=0.9)
axs[0].set_title("Does the depth regression move the zone?", fontsize=11.5, weight="bold")
axs[1].barh(y-0.2, b.jacc_raw_vs_depth, height=0.38, color="#c44e52", label="uncorrected")
axs[1].barh(y+0.2, b.jacc_dreg_vs_depth, height=0.38, color="#55a868", label="depth-regressed")
axs[1].set_yticks(y); axs[1].set_yticklabels([]); axs[1].legend(frameon=False, fontsize=9)
axs[1].set_xlabel("Jaccard with the sequencing-depth hot zone", fontsize=9.5)
axs[1].set_title("Is the zone just a map of depth?", fontsize=11.5, weight="bold")
for ax in axs:
    ax.grid(axis="x", alpha=0.2, lw=0.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.suptitle("Depth-correction bake-off", fontsize=15, color="#c0392b", weight="bold", y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(FIG/"F05_depth_bakeoff.png", dpi=170, bbox_inches="tight")
fig.savefig(FIG/"F05_depth_bakeoff.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote F05_depth_bakeoff", flush=True)
print("\nSTAGE 05 FIGURES DONE", flush=True)
