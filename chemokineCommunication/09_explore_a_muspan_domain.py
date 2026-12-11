# %% [markdown]
# # 09 - Open a saved MuSpAn domain
#
# One domain was saved per chemokine family per tissue section (stage 05). Change `SECTION` and `FAMILY`
# and re-run. Nothing is written.
#
# Families: CXCR3, CCR5, CCR2, CCR1, CXCR4, CXCR6, CXCR2, CCR7. Sections: `<condition>_<tumor>_<replicate>`,
# e.g. `RTCyPSCA_1_4` (tumor 1 is the irradiated one in the RT arms).

# %%
import warnings; warnings.filterwarnings("ignore")
import contextlib, io
import matplotlib.pyplot as plt
import muspan as ms

SECTION, FAMILY = "RTCyPSCA_1_4", "CXCR3"
ROOT = "/Users/janzules/Roselab/Spatial/CAR_T/results/chemokine_communication/muspan/domains"
domain = ms.io.load_domain(f"{ROOT}/{FAMILY}/{SECTION}.muspan", print_summary=False)
print(domain)
domain.print_collections()

# %% [markdown]
# ## Ligand sources, receivers, hot zones, and the real tissue outline

# %%
COLORS = {"source": "#f1605d", "receiver": "#4d7c0f", "control": "#c9c9c9"}
domain.update_colors(COLORS, colors_to_update="labels", label_name="role")
fig, ax = plt.subplots(1, 2, figsize=(15, 6.5))
for a, who in zip(ax, (["source", "receiver"], ["control"])):
    ms.visualise.visualise(domain, color_by=("constant", "#f3f3f3"), objects_to_plot=("Collection", "Tissue"), ax=a, add_cbar=False)
    ms.visualise.visualise(domain, color_by="role", objects_to_plot=ms.query.query(domain, ("label", "role"), "in", who), marker_size=3, ax=a, add_cbar=False)
    ms.visualise.visualise(domain, color_by=("constant", "#22d3ee"), objects_to_plot=("Collection", "IFNg hot zones"), ax=a, add_cbar=False, shape_kwargs=dict(alpha=.45), add_scalebar=True, scalebar_kwargs=dict(size=500, label="500 um", loc="lower right", fontproperties=dict(size=9)))
    a.invert_yaxis(); a.set_title(" + ".join(who))
plt.show()

# %% [markdown]
# ## How close do receivers sit to the ligand's sources?
#
# Read the two curves against each other. The controls have the same sequencing depth as the receivers, so
# the gap between the curves is the part that is not depth, tissue shape or cell density.

# %%
A, B, C = ("Collection", "Sources"), ("Collection", "Receivers"), ("Collection", "Control cells")
kw = dict(include_boundaries=("Collection", "Tissue"), max_R=200, annulus_step=20, annulus_width=20, exclude_zero=True)
with contextlib.redirect_stdout(io.StringIO()):
    r, g_receivers = ms.spatial_statistics.cross_pair_correlation_function(domain, A, B, **kw)
    r, g_controls = ms.spatial_statistics.cross_pair_correlation_function(domain, A, C, **kw)
plt.figure(figsize=(6, 4)); plt.plot(r + 10, g_receivers, lw=2, color="#4d7c0f", label="receivers"); plt.plot(r + 10, g_controls, lw=2, color="#9a9a9a", label="control cells")
plt.axhline(1, color="k", lw=.6); plt.xlabel("distance from a ligand source (um)"); plt.ylabel("g(r)"); plt.legend(frameon=False); plt.title(f"{SECTION}, {FAMILY}"); plt.show()

# %% [markdown]
# ## Where do they gather? (topographical correlation map)
#
# Red: more receivers within 100 um of the local ligand sources than the tissue average. Blue: fewer.
#
# **Do not call MuSpAn 1.2.5's TCM without the patch below.** It gives every source away from the tissue edge
# a circle area of 1 um^2, so the map saturates wherever a single receiver is nearby (details in
# `05_muspan_domains.py`). Also keep `2 * kernel_radius / mesh_step` even, or it raises a shape error.

# %%
import sys, numpy as np
mod = sys.modules["muspan.spatial_statistics.topographical_correlation_map"]
if not getattr(mod, "_area_fixed", False):
    orig = mod.update_circle_areas_using_boundaries
    mod.update_circle_areas_using_boundaries = lambda p, areas, dist, radius, *a: orig(p, np.full(len(p), np.pi * radius**2), dist, radius, *a)
    mod._area_fixed = True
with contextlib.redirect_stdout(io.StringIO()):
    tcm = ms.spatial_statistics.topographical_correlation_map(domain, A, B, include_boundaries=("Collection", "Tissue"), radius_of_interest=100, kernel_radius=150, kernel_sigma=50, mesh_step=10)
fig, ax = plt.subplots(figsize=(8, 7)); ms.visualise.visualise_topographical_correlation_map(domain, tcm, ax=ax); ax.invert_yaxis(); plt.show()
