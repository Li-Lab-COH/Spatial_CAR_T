# %% [markdown]
# # 12 - Co-localization on the continuous Gi* field, and what the 5% zone is still for
#
# **Why this stage exists.** Three decisions, taken 2026-11-24:
#
# 1. **Gi\* is a measurement, not a hypothesis test.** It pools a cell with its neighbours to
#    estimate how locally elevated a field is. Asking "is this cell significantly hot" and then
#    correcting across 65,000 autocorrelated cells is the wrong frame - the FDR columns were
#    never used to define a zone, and keeping them in the outputs only invites the misreading.
#    **They are removed** (see S5 and the patch to stage 03).
# 2. **With significance gone, a zone is purely a definition**, so it has to earn its place. For
#    the question *"do these two programs occupy the same territory?"* it does not: the
#    **correlation between the two Gi\* fields across every cell in the section** answers the same
#    question with no threshold, every cell, and a cleaner null. That becomes the **primary**
#    co-localization statistic here.
# 3. **The 5% zone is kept** for the questions that genuinely need a set of cells - cell-type
#    composition and odds ratios, distance-to-nearest, and anything drawn on tissue. A
#    correlation cannot say "M1-like macrophages are 13x enriched in MHC-II territory".
#
# **And it changes a conclusion.** The zone-based test called the CD73 / MHC-II dissociation
# significant at **both** tumor sites. The continuous test finds it only at **Tu2**, and at Tu1
# the *depth control* is the thing that comes out significant. S2 and S3 show this; S6 states
# what should now be claimed.
#
# **Plus** the single-cell CD73 result is tested here directly (S4), and the zero-cell
# pseudocount bug in the stage-09 composition table is fixed (S5).
#
# Outputs: `results/rt_advantage/spatial_validation/colocalization/`.

# %%
import warnings; warnings.filterwarnings("ignore")
import itertools, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
ROOT = PROJ/"results/rt_advantage/spatial_validation"
QC, HOT = ROOT/"qc", ROOT/"hotspots"
OUT = ROOT/"colocalization"; FIG = OUT/"figures"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
K_PRIM, Q = 25, 0.05

mpl.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold",
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})

# --- the design, with sections collapsed to animals ------------------------------------------
# RTCyPSCA_1_2 and RTCyPSCA_1_5 are two sections of ONE mouse (manifest `mouse` column reads
# RTCyPSCA_1_2_1 / RTCyPSCA_1_2_2). The derived `animal` column is wrong - it was built from
# `replicate_num`, which only counts sections. RT+PSCA Tu1 is n = 3 animals, not 4.
MAN = pd.read_csv(QC/"sample_manifest.csv", dtype=str)
MAN["animal_true"] = MAN.mouse.str.replace(r"_1_2_[12]$", "_1_2", regex=True)
DUP = MAN[MAN.tissue != MAN.mouse][["tissue", "condition", "tumor_loc", "mouse", "animal_true"]]
print("sections whose mouse id differs from the tissue id:")
print(DUP.to_string(index=False))
print(f"\nanimals per arm x site:\n"
      f"{MAN.groupby(['condition','tumor_loc']).animal_true.nunique().unstack().to_string()}")

ARMS = {"CyPSCA": (1, 0), "RTCyPSCA": (1, 1), "CyT72": (0, 0), "RTCyT72": (0, 1)}
PRETTY = {"CyPSCA": "PSCA", "RTCyPSCA": "RT+PSCA", "CyT72": "TAG72",
          "RTCyT72": "RT+TAG72", "NoTx": "NoTx"}

# %% [markdown]
# ## S1 - Inference helpers
#
# Exact relabeling throughout, the mouse as the unit. Every p is reported with the **floor** its
# design imposes, because at 2-4 animals an arm the floor is often above 0.05 and a p that looks
# null may simply be the smallest value the test can return.

# %%
def exact(a, b):
    """Two-sample exact relabeling. Returns (difference of means, p, attainable floor)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    y = np.r_[a, b]; k, n = len(a), len(a) + len(b)
    obs = a.mean() - b.mean()
    v = np.array([y[list(c)].mean() - y[[i for i in range(n) if i not in c]].mean()
                  for c in itertools.combinations(range(n), k)])
    return obs, float(np.mean(np.abs(v) >= abs(obs) - 1e-12)), 1 / len(v)

def exact_pooled(pairs):
    """Stratified exact relabeling: average the per-stratum difference over the product null."""
    Vs = []
    for a, b in pairs:
        a, b = np.asarray(a, float), np.asarray(b, float)
        y = np.r_[a, b]; k, n = len(a), len(a) + len(b)
        Vs.append(np.array([y[list(c)].mean() - y[[i for i in range(n) if i not in c]].mean()
                            for c in itertools.combinations(range(n), k)]))
    V = Vs[0]
    for k_, vb in enumerate(Vs[1:], start=2):
        V = ((V[:, None] * (k_ - 1) + vb[None, :]) / k_).ravel()
    est = float(np.mean([v[0] for v in Vs]))
    return est, float(np.mean(np.abs(V) >= abs(est) - 1e-12)), 1 / len(V)

def interaction(cell):
    """CAR x RT. cell maps (car_psca, rt) -> array. Returns est and p on BOTH permutation axes."""
    stat = lambda q: ((q[(1, 1)].mean() - q[(1, 0)].mean())
                      - (q[(0, 1)].mean() - q[(0, 0)].mean()))
    est, ps = stat(cell), []
    for axis in ("car", "rt"):
        bl = [((1, 0), (0, 0)), ((1, 1), (0, 1))] if axis == "car" \
             else [((1, 1), (1, 0)), ((0, 1), (0, 0))]
        opts = []
        for A, B in bl:
            y = np.r_[cell[A], cell[B]]; k, n = len(cell[A]), len(cell[A]) + len(cell[B])
            opts.append([(y[list(c)], y[[i for i in range(n) if i not in c]])
                         for c in itertools.combinations(range(n), k)])
        v = np.array([stat({bl[0][0]: a[0], bl[0][1]: a[1], bl[1][0]: b[0], bl[1][1]: b[1]})
                      for a in opts[0] for b in opts[1]])
        ps.append(float(np.mean(np.abs(v) >= abs(est) - 1e-12)))
    return est, ps[0], ps[1]
# %% [markdown]
# ## S2 - Primary: co-localization on the continuous field
#
# For each section, the Pearson correlation between two Gi\* z fields across **every** cell.
# No threshold, no zone, no multiple-testing correction on cells. Both fields are already
# z-scored within section, so `r` is directly comparable across sections.
#
# `r < 0` = the two programs occupy different territory. `r > 0` = the same territory.
#
# Every biological pair is run beside the same pair against the **depth field**, which is the
# control that decides whether a result is tissue biology or sequencing-depth geography.

# %%
FIELDS = {"CD73": "z__g_Nt5e__dreg", "CD39": "z__g_Entpd1__dreg", "CD38": "z__g_Cd38__dreg",
          "CD203a": "z__g_Enpp1__dreg", "MHC-II": "z__MHCII_custom__dreg",
          "cytotoxic": "z__Cytotoxic_custom__dreg", "IFN-γ": "z__IFNg_custom__dreg",
          "cAMP": "z__cAMP_response__dreg", "PGE2": "z__PGE2_response__dreg",
          "depth": "z__depth_log10umi"}
Z = pd.read_parquet(HOT/f"gistar_z_k{K_PRIM}.parquet", columns=["tissue"] + list(FIELDS.values()))
print(f"loaded {len(Z):,} cells x {len(FIELDS)} fields at k={K_PRIM}")

names = list(FIELDS)
rows = []
for tis, d in Z.groupby("tissue", observed=True):
    C = np.corrcoef(d[[FIELDS[n] for n in names]].to_numpy().T)
    for i, j in itertools.combinations(range(len(names)), 2):
        rows.append(dict(tissue=tis, a=names[i], b=names[j], r=float(C[i, j])))
R = pd.DataFrame(rows).merge(MAN[["tissue", "condition", "tumor_loc", "animal_true"]], on="tissue")
R.to_csv(OUT/"S2_field_correlations_by_section.csv", index=False)
A = R.groupby(["a", "b", "tumor_loc", "condition", "animal_true"], as_index=False).r.mean()

def psca_effect(a_, b_, site):
    d = A[(((A.a == a_) & (A.b == b_)) | ((A.a == b_) & (A.b == a_))) & (A.tumor_loc == site)]
    p_ = d[d.condition.isin(["CyPSCA", "RTCyPSCA"])].r.to_numpy()
    t_ = d[d.condition.isin(["CyT72", "RTCyT72"])].r.to_numpy()
    if len(p_) < 2 or len(t_) < 2: return None
    return (p_.mean(), t_.mean()) + exact(p_, t_)

PAIRS = [("CD73", "MHC-II"), ("CD73", "cytotoxic"), ("CD73", "IFN-γ"),
         ("CD73", "cAMP"), ("CD73", "PGE2"), ("CD73", "CD39"), ("CD73", "CD38"),
         ("MHC-II", "cytotoxic"), ("MHC-II", "IFN-γ"), ("cytotoxic", "IFN-γ"),
         ("depth", "MHC-II"), ("depth", "cytotoxic"), ("depth", "IFN-γ"), ("depth", "CD73"),
         ("depth", "cAMP"), ("depth", "CD38")]
res = []
for a_, b_ in PAIRS:
    for site in ["1", "2"]:
        o = psca_effect(a_, b_, site)
        if o is None: continue
        mp, mt, est, p, fl = o
        res.append(dict(pair=f"{a_} x {b_}", a=a_, b=b_, site="Tu" + site,
                        r_PSCA=mp, r_TAG72=mt, diff=est, p=p, floor=fl,
                        is_control=(a_ == "depth" or b_ == "depth")))
CO = pd.DataFrame(res); CO.to_csv(OUT/"S2_psca_effect_on_field_correlation.csv", index=False)
print("\nPSCA vs TAG72 effect on the whole-field correlation (RT strata pooled, animal level)\n")
print(f"{'pair':24s} {'site':5s} {'r PSCA':>7s} {'r TAG72':>8s} {'diff':>7s} {'p':>7s} {'floor':>6s}")
for _, r_ in CO.iterrows():
    tag = "   <- CONTROL" if r_.is_control else ("  *" if r_.p < .05 else "")
    print(f"{r_.pair:24s} {r_.site:5s} {r_.r_PSCA:7.3f} {r_.r_TAG72:8.3f} "
          f"{r_['diff']:+7.3f} {r_.p:7.3f} {r_.floor:6.3f}{tag}")
# %% [markdown]
# **Read.** A pair A × B has **two** depth controls — depth × A and depth × B — and the honest
# standard is that *both* must be null. Applying that:
#
# | result | site | estimate | p | worst depth control |
# |---|---|---|---|---|
# | **PSCA separates CD73 and CD38 territory** | Tu1 | −0.105 | **0.009** | **p 0.251 — clean** |
# | **PSCA couples MHC-II and cytotoxic territory** | Tu2 | +0.303 | **0.002** | **p 0.063 — clean** |
# | **PSCA couples cytotoxic and IFN-γ territory** | Tu2 | +0.226 | **0.011** | **p 0.063 — clean** |
# | CD73 excludes MHC-II territory more under PSCA | Tu2 | −0.280 | 0.006 | p 0.019 — *depth × CD73 fails* |
# | CD73 excludes cytotoxic territory more under PSCA | Tu2 | −0.211 | 0.004 | p 0.019 — *depth × CD73 fails* |
# | PSCA couples MHC-II with cytotoxic / IFN-γ | Tu1 | +0.301 / +0.277 | 0.016 / 0.014 | p 0.009 — *depth × MHC-II fails* |
# | CD73 × IFN-γ | Tu1 / Tu2 | +0.133 / −0.073 | 0.128 / 0.335 | — |
#
# Four things follow.
#
# 1. **The best-supported spatial claim in this project is not the one that has been headlined.**
#    *PSCA couples the MHC-II, cytotoxic and IFN-γ fields into one territory* is significant at
#    Tu2 with clean controls (p 0.002 and 0.011), and the correlations are large: MHC-II ×
#    cytotoxic r = +0.61 under PSCA against +0.30 under TAG72.
# 2. **A new, fully clean result.** PSCA pushes **CD73 and CD38 territory apart at Tu1**
#    (−0.02 under PSCA vs +0.09 under TAG72, p 0.009, both controls null). The single-cell relay
#    model has CD38 and CD73 acting in *different* cells, and this is the first spatial statistic
#    that supports the separation. It does **not** revive the adjacency claim killed in stage 07b
#    — different territory is not the same as adjacent-but-offset — but unlike that analysis it
#    is not built on detection calls, so it is not vulnerable to the same confound.
# 3. **The CD73 exclusion claims carry a depth caveat at Tu2 that stages 10-11 did not report.**
#    The *CD73 field itself* has a different relationship to sequencing depth under PSCA than
#    under TAG72 at Tu2 (depth × CD73, +0.129, p 0.019). The exclusion of MHC-II and cytotoxic
#    territory from CD73 territory is large and consistent, but it cannot be cleanly separated
#    from a PSCA-specific change in where CD73 reads fall. This is the same standing caveat the
#    project already carries on every CD73 claim; here it has a number attached.
# 4. **The IFN-γ dissociation survives dropping the zone.** IFN-γ is the one program whose
#    territory CD73 does not avoid (p 0.128 / 0.335) while MHC-II and cytotoxic clearly do. That
#    was the headline of stages 10-11 and it is threshold-free.
#
# ## S3 - What the 5% cut does, and does not, change
#
# If the zone is a definition rather than a test, the honest check is simply: does the answer
# depend on where the cut is put? Each threshold rebuilds both zones, recomputes the Jaccard
# over its own chance value, and reruns the same PSCA contrast.

# %%
def zone_fold(q, refcol, progcol):
    lo = Z[refcol] <= Z.groupby("tissue", observed=True)[refcol].transform(lambda v: v.quantile(q))
    hi = Z[progcol] >= Z.groupby("tissue", observed=True)[progcol].transform(lambda v: v.quantile(1 - q))
    ch = (q * q) / (2 * q - q * q)
    out = []
    for tis, idx in Z.groupby("tissue", observed=True).indices.items():
        a, b = lo.to_numpy()[idx], hi.to_numpy()[idx]
        out.append(dict(tissue=tis, fold=((a & b).sum() / max((a | b).sum(), 1)) / ch))
    return pd.DataFrame(out).merge(MAN[["tissue", "condition", "tumor_loc", "animal_true"]], on="tissue")

sweep = []
for q in [0.025, 0.05, 0.10, 0.20]:
    for ref, refcol in [("CD73", FIELDS["CD73"]), ("depth", FIELDS["depth"])]:
        for prog in ["MHC-II", "cytotoxic", "IFN-γ"]:
            F = zone_fold(q, refcol, FIELDS[prog])
            Af = F.groupby(["tumor_loc", "condition", "animal_true"], as_index=False).fold.mean()
            for site in ["1", "2"]:
                s = Af[Af.tumor_loc == site]
                p_ = s[s.condition.isin(["CyPSCA", "RTCyPSCA"])].fold.to_numpy()
                t_ = s[s.condition.isin(["CyT72", "RTCyT72"])].fold.to_numpy()
                est, p, fl = exact(p_, t_)
                sweep.append(dict(q=q, ref=ref, program=prog, site="Tu" + site,
                                  med_PSCA=np.median(p_), med_TAG72=np.median(t_),
                                  diff=est, p=p))
SW = pd.DataFrame(sweep); SW.to_csv(OUT/"S3_zone_threshold_sweep.csv", index=False)
print("Zone-size sweep. 'diff' = PSCA minus TAG72 in units of fold-over-chance overlap.\n")
for site in ["Tu1", "Tu2"]:
    print(f"--- {site} ---")
    w = SW[SW.site == site].pivot_table(index=["program", "ref"], columns="q", values=["diff", "p"])
    print(w.round(3).to_string()); print()
# %% [markdown]
# **Read — the cut is not arbitrary, but it is not innocent either.**
#
# * **The zone result is robust to where the cut goes.** CD73-cold × MHC-II is significant at
#   every threshold from 2.5% to 20%, at both sites (p 0.002–0.022). The fold compresses as the
#   zone widens, which is mechanical. IFN-γ is null at every threshold at both sites, so the
#   dissociation does not depend on the cut either.
# * **But at Tu1 the zone and the whole-field correlation disagree.** Zone: p 0.016–0.021.
#   Continuous: p 0.852. The effect at Tu1 lives **entirely in the tails** — the extremes
#   separate while the bulk of the field does not. At Tu2 both methods agree (zone p 0.002–0.022,
#   continuous p 0.006).
# * **Which reading is right is decided by the control, and the control says be careful at Tu1.**
#   Tu1's depth control climbs toward significance as the zone widens (p 0.074 at q = 0.20) and
#   is outright significant in the continuous test (depth × MHC-II, −0.246, p 0.009). Tu2's depth
#   control is null in every test at every threshold.
#
# **So: report Tu2. Treat Tu1 as unresolved.** That is a real change from stages 10-11, which
# reported both sites.

# %% [markdown]
# ## S4 - Does spatial validate the single-cell CD73 result at Tu1?
#
# The single-cell finding being tested: **RT lowers CD73 in myeloid cells at the irradiated
# tumor**, as a CAR × RT interaction (M1-like p 0.040, intermediate 0.010, classical monocyte
# 0.005, patrolling monocyte 0.020).
#
# A section-level mean cannot test this - between-section expression magnitude in this dataset is
# dominated by a section-level nuisance axis (section-mean MHC-II and section-mean CD73 are
# anticorrelated at r −0.24 to −0.73 across sections, and PC1 of the section-level readouts is
# 53% of the variance and loads on everything including depth). The readout that survives is
# **expression relative to the rest of the same section**: residualize the gene on log10 UMI
# within section, z-score within section, then average within a cell type. A section-level shift
# cancels exactly.

# %%
SCOL = ["tissue", "c2l_consolidated", "total_umi",
        "g_Nt5e", "g_Entpd1", "g_Cd38", "g_Enpp1", "MHCII_custom", "g_Cd74", "IFNg_custom"]
CELLS = pd.read_parquet(QC/"cell_scores.parquet", columns=SCOL)
CELLS["lu"] = np.log10(CELLS.total_umi.clip(lower=1)).astype("float32")
GEN = ["g_Nt5e", "g_Entpd1", "g_Cd38", "g_Enpp1", "MHCII_custom", "g_Cd74", "IFNg_custom"]

rel = {}
tcode = CELLS.tissue.values
for g in GEN:
    y = CELLS[g].to_numpy(float); x = CELLS.lu.to_numpy(float)
    df = pd.DataFrame({"t": tcode, "y": y, "x": x})
    gb = df.groupby("t", observed=True)
    xm, ym = gb.x.transform("mean").to_numpy(), gb.y.transform("mean").to_numpy()
    sxy = gb.apply(lambda s: ((s.x - s.x.mean()) * (s.y - s.y.mean())).sum(), include_groups=False)
    sxx = gb.apply(lambda s: ((s.x - s.x.mean()) ** 2).sum(), include_groups=False)
    b = (sxy / sxx).reindex(tcode).to_numpy()
    r_ = (y - ym) - b * (x - xm)                       # within-section depth residual
    rs = pd.Series(r_)
    gb2 = rs.groupby(tcode, observed=True)
    rel[g + "_rel"] = ((rs - gb2.transform("mean")) / gb2.transform("std")).astype("float32").to_numpy()
# depth itself, standardized the same way, as the control readout
lus = CELLS.lu
gb3 = lus.groupby(tcode, observed=True)
rel["depth_rel"] = ((lus - gb3.transform("mean")) / gb3.transform("std")).astype("float32").to_numpy()

REL = pd.concat([CELLS[["tissue", "c2l_consolidated"]].reset_index(drop=True),
                 pd.DataFrame(rel)], axis=1)
MYE = ["M1_like_Mac", "M2_like_Mac", "Classical_Mono", "cDC"]
sel = REL[REL.c2l_consolidated.isin(MYE + ["Cancer_cell", "CD8_T", "NK"])]
gg = sel.groupby(["tissue", "c2l_consolidated"], observed=True)
SEC = gg.mean(numeric_only=True).reset_index(); SEC["n_cells"] = gg.size().values
SEC = SEC[SEC.n_cells >= 50].merge(MAN[["tissue", "condition", "tumor_loc", "animal_true"]], on="tissue")
SEC.to_csv(OUT/"S4_relative_expression_by_section_celltype.csv", index=False)
print(f"{len(SEC)} section x cell-type rows with >=50 cells")
# %%
RCOLS = ["g_Nt5e_rel", "g_Entpd1_rel", "g_Cd38_rel", "g_Enpp1_rel",
         "MHCII_custom_rel", "g_Cd74_rel", "IFNg_custom_rel", "depth_rel"]
NICE_R = {"g_Nt5e_rel": "CD73 (Nt5e)", "g_Entpd1_rel": "CD39 (Entpd1)", "g_Cd38_rel": "CD38",
          "g_Enpp1_rel": "CD203a (Enpp1)", "MHCII_custom_rel": "MHC-II module",
          "g_Cd74_rel": "Cd74", "IFNg_custom_rel": "IFN-γ module",
          "depth_rel": "log10 UMI  <- CONTROL"}
T1 = SEC[SEC.tumor_loc == "1"]
COMP = T1[T1.c2l_consolidated.isin(MYE)].groupby(["condition", "animal_true"],
                                                 as_index=False)[RCOLS].mean()
COMP.to_csv(OUT/"S4_myeloid_composite_tu1.csv", index=False)

rows = []
print("Tu1, myeloid composite (M1-like + M2-like + classical mono + cDC, averaged per animal).")
print("Readout: expression relative to the rest of the same section.\n")
print(f"{'readout':24s} {'PSCA':>6s} {'RT+P':>6s} {'TAG':>6s} {'RT+T':>6s} | "
      f"{'RT|PSCA':>8s} {'p':>6s} | {'RT|TAG':>7s} {'p':>6s} | {'RT pooled':>10s} {'p':>7s} | "
      f"{'CARxRT':>7s} {'pCAR':>6s} {'pRT':>6s}")
for v in RCOLS:
    cell = {ARMS[c]: g[v].to_numpy() for c, g in COMP.groupby("condition") if c in ARMS}
    if len(cell) < 4: continue
    rp, prp, _ = exact(cell[(1, 1)], cell[(1, 0)])
    rt, prt, _ = exact(cell[(0, 1)], cell[(0, 0)])
    pe, pp, pf = exact_pooled([(cell[(1, 1)], cell[(1, 0)]), (cell[(0, 1)], cell[(0, 0)])])
    ie, pc, pr = interaction(cell)
    rows.append(dict(readout=NICE_R[v], rt_psca=rp, p_rt_psca=prp, rt_tag=rt, p_rt_tag=prt,
                     rt_pooled=pe, p_rt_pooled=pp, floor_pooled=pf,
                     carxrt=ie, p_permCAR=pc, p_permRT=pr))
    print(f"{NICE_R[v]:24s} {cell[(1,0)].mean():6.2f} {cell[(1,1)].mean():6.2f} "
          f"{cell[(0,0)].mean():6.2f} {cell[(0,1)].mean():6.2f} | {rp:+8.2f} {prp:6.3f} | "
          f"{rt:+7.2f} {prt:6.3f} | {pe:+10.2f} {pp:7.4f} | {ie:+7.2f} {pc:6.3f} {pr:6.3f}")
CD73T = pd.DataFrame(rows); CD73T.to_csv(OUT/"S4_tu1_myeloid_rt_effects.csv", index=False)

# per population, and the depth-adjusted version of the pooled test
print("\nper myeloid population, RT effect on relative CD73:")
perpop = []
for ct in MYE:
    g = T1[T1.c2l_consolidated == ct].groupby(["condition", "animal_true"],
                                              as_index=False).g_Nt5e_rel.mean()
    cells = {c: s.g_Nt5e_rel.to_numpy() for c, s in g.groupby("condition")}
    o1 = exact(cells["RTCyPSCA"], cells["CyPSCA"]) if {"RTCyPSCA", "CyPSCA"} <= cells.keys() else (np.nan,)*3
    o2 = exact(cells["RTCyT72"], cells["CyT72"]) if {"RTCyT72", "CyT72"} <= cells.keys() else (np.nan,)*3
    perpop.append(dict(cell_type=ct, rt_psca=o1[0], p_psca=o1[1], rt_tag=o2[0], p_tag=o2[1]))
    print(f"  {ct:18s} RT|PSCA {o1[0]:+.2f} (p {o1[1]:.3f})   RT|TAG72 {o2[0]:+.2f} (p {o2[1]:.3f})")
pd.DataFrame(perpop).to_csv(OUT/"S4_tu1_cd73_by_population.csv", index=False)

x = COMP.depth_rel.to_numpy(); y = COMP.g_Nt5e_rel.to_numpy()
COMP["cd73_adj"] = y - np.polyval(np.polyfit(x, y, 1), x)
cj = {ARMS[c]: g.cd73_adj.to_numpy() for c, g in COMP.groupby("condition") if c in ARMS}
pe2, pp2, _ = exact_pooled([(cj[(1, 1)], cj[(1, 0)]), (cj[(0, 1)], cj[(0, 0)])])
print(f"\ncorr(relative CD73, relative depth) across the {len(COMP)} Tu1 animals = "
      f"{np.corrcoef(x, y)[0,1]:+.2f}")
print(f"pooled RT effect, depth-adjusted: {pe2:+.2f}  p {pp2:.4f}")
json.dump(dict(pooled_rt=float(CD73T.loc[CD73T.readout.str.startswith('CD73'),'rt_pooled'].iloc[0]),
               p_pooled=float(CD73T.loc[CD73T.readout.str.startswith('CD73'),'p_rt_pooled'].iloc[0]),
               pooled_rt_depth_adj=float(pe2), p_depth_adj=float(pp2),
               corr_cd73_depth=float(np.corrcoef(x, y)[0, 1])),
          open(OUT/"S4_headline.json", "w"), indent=1)
# %% [markdown]
# **Read — the single-cell result is half validated.**
#
# | | PSCA | RT+PSCA | TAG72 | RT+TAG72 |
# |---|---|---|---|---|
# | relative myeloid CD73 | −0.25 | **−0.39** | −0.12 | **−0.31** |
#
# | contrast | estimate | p |
# |---|---|---|
# | RT in the PSCA background | −0.13 | 0.114 |
# | RT in the TAG72 background | −0.18 | 0.100 *(the floor at 3v2)* |
# | **RT pooled over both backgrounds** | **−0.16** | **0.0086** |
# | RT pooled, adjusted for the depth shift | −0.11 | **0.0143** |
# | **CAR × RT** | **+0.05** | **0.64 / 0.71** |
#
# * **The direction validates.** RT lowers myeloid CD73 at the irradiated tumor, relative to the
#   rest of the same section. 7 of the 8 population × background combinations are negative.
# * **The CAR-specificity does not.** TAG72 drops as much as PSCA (−0.18 vs −0.13), so the
#   interaction that carries the single-cell result is flat here. Spatially this is an **RT main
#   effect**, not a CAR × RT interaction.
# * **It is not depth.** The depth readout itself does not move (pooled −0.20, p 0.177), and
#   adjusting CD73 for the per-animal depth shift leaves the effect intact (p 0.0143).
# * **CD73 is the only readout that moves.** Of seven tested, CD39 is marginal (p 0.057) in the
#   *opposite* direction and the rest are flat. CD73 was the pre-specified hypothesis carried
#   over from single cell, which is the one situation where a single significant result among
#   several readouts is legitimate - but it is one test, not a screen that survived correction.

# %% [markdown]
# ## S5 - Two fixes to earlier stages
#
# ### 5a. Zero-cell rows in the stage-09 composition table read as maximal enrichment
#
# When a cell type has **no cells at all** in a section, `log2_or` falls back to the
# pure-pseudocount value **+4.25** = log2(0.95 / 0.05). It means *no data* but enters every
# downstream mean and median as *maximally enriched*. This is not rare: it is **25% of
# `M1_like_Mac` rows** (8 of the 32 sections contain no M1-like macrophages) and 12.5% of
# `Classical_Mono`.
#
# It already manufactured one false result. A CAR × RT interaction on M1-like macrophages in the
# MHC-II zone at Tu2 came out at +3.5 SD, p 0.007 on both permutation axes, with a clean depth
# control - built entirely from two TAG72 sections that contain zero M1-like macrophages.

# %%
# read the ORIGINAL table so the fix is demonstrated, not silently already applied
CO9 = pd.read_csv(ROOT/"zones_by_condition/_superseded_pseudocount/zone_composition_by_section.csv",
                  dtype={"tumor_loc": str})
CO9["no_cells_in_section"] = (CO9.pct_in == 0) & (CO9.pct_out == 0)
n_bad = int(CO9.no_cells_in_section.sum())
print(f"rows where the cell type is absent from the whole section: {n_bad} of {len(CO9)} "
      f"({n_bad/len(CO9):.1%})")
print(CO9[CO9.no_cells_in_section].groupby("cell_type").size().rename("n_rows").to_string())
CO9.loc[CO9.no_cells_in_section, ["log2_or"]] = np.nan          # no data is not enrichment
CO9.to_csv(ROOT/"zones_by_condition/zone_composition_by_section.csv", index=False)
print(f"\nrewrote zone_composition_by_section.csv "
      f"({n_bad} log2_or values set to NaN, flagged by `no_cells_in_section`)")

print("\nEffect on the published M1-like 'hinge' numbers (median odds ratio over sections):")
print(f"{'zone':14s} {'as published':>13s} {'corrected':>10s}")
for z in ["MHCII_hot", "Cytotox_hot", "IFNg_hot", "CD73_hot", "CD73_cold", "depth_hot"]:
    d = CO9[(CO9.zone == z) & (CO9.cell_type == "M1_like_Mac")]
    a = 2 ** d.log2_or.fillna(np.log2(19)).median()      # what the published table did
    b = 2 ** d.log2_or.median()                          # NaN-dropped
    print(f"{z:14s} {a:13.2f} {b:10.2f}")

# %% [markdown]
# **The published hinge claim survives and strengthens** — M1-like macrophages in the MHC-II zone
# go from OR 19.0 to 13.3, in the cytotoxic zone 6.2 to 4.9, and the exclusion near CD73-high
# cells deepens from 0.20 to **0.09**. The pseudocount was biasing those numbers toward the null.
#
# One caveat found at the same time: M1-like exclusion from the **depth-hot control zone** is
# 0.18, only about half as deep as from the CD73-hot zone (0.09). That exclusion is roughly 2×
# beyond its control, not cleanly separated from it.
#
# ### 5b. The FDR / significance columns are removed from stage 03
#
# `gistar_z_k*.parquet` carried 66 `hot__<field>` / `cold__<field>` boolean columns derived from
# the saddlepoint tail probability with BH across cells. **They never defined a zone** — stages
# 09-11 all recompute the 5% quantile from `z__<field>` — but they flag 8-25% of cells and are
# easy to mistake for the zone, which is a much larger and differently-shaped set. They encode a
# significance question that Gi\* should not be asked. `12b_strip_fdr_columns.py` removes them
# and `frac_hot*` / `frac_cold*` from `hotzone_summary.csv`; the originals move to
# `hotspots/_superseded_fdr/`. Stage 03 is patched so future runs do not emit them.
# `null_comparison.csv` and `saddlepoint_vs_mc.csv` are kept as methods documentation of a
# calculation no longer used for anything.
# %% [markdown]
# ## S6 - Figures

# %%
# ---- F1: the primary co-localization result, with every control beside it ---------------------
BIO = [("CD73", "MHC-II"), ("CD73", "cytotoxic"), ("CD73", "IFN-γ"), ("CD73", "CD38"),
       ("CD73", "CD39"), ("CD73", "cAMP"), ("MHC-II", "cytotoxic"), ("MHC-II", "IFN-γ"),
       ("cytotoxic", "IFN-γ")]
CTRL = {"CD73": "depth x CD73", "MHC-II": "depth x MHC-II", "cytotoxic": "depth x cytotoxic",
        "IFN-γ": "depth x IFN-γ", "CD38": "depth x CD38", "cAMP": "depth x cAMP"}
fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), sharey=True)
for ax, site in zip(axes, ["Tu1", "Tu2"]):
    lab, est, pv, ctrl_p = [], [], [], []
    for a_, b_ in BIO:
        row = CO[(CO.pair == f"{a_} x {b_}") & (CO.site == site)]
        if row.empty: continue
        lab.append(f"{a_} × {b_}"); est.append(float(row["diff"].iloc[0])); pv.append(float(row.p.iloc[0]))
        cs = [CO[(CO.pair == CTRL[x]) & (CO.site == site)].p for x in (a_, b_) if x in CTRL]
        ctrl_p.append(min([float(c.iloc[0]) for c in cs if len(c)], default=np.nan))
    y = np.arange(len(lab))[::-1]
    col = ["#b03a2e" if (p < .05 and cp >= .05) else "#d6a2a2" if p < .05 else "#aab7c4"
           for p, cp in zip(pv, ctrl_p)]
    ax.axvline(0, color="#1b2631", lw=.9)
    ax.scatter(est, y, s=110, c=col, zorder=3, ec="white", lw=.8)
    for yy, e, p, cp in zip(y, est, pv, ctrl_p):
        txt = f"p {p:.3f}" + ("" if cp >= .05 or p >= .05 else f"  (ctrl p {cp:.3f})")
        side = 1 if e >= 0 else -1
        if e < -0.24: side = 1                      # keep long labels off the left edge
        ax.text(e + side * 0.012, yy, txt, va="center",
                ha="left" if side > 0 else "right", fontsize=7.4,
                color="#1b2631" if p < .05 else "#7f8c8d")
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=8.6)
    ax.set_xlim(-0.46, 0.46); ax.set_xlabel("PSCA − TAG72 effect on the whole-field correlation")
    ax.set_title(site, loc="left", fontsize=10.5)
    ax.grid(axis="y", color="#f0f3f5", lw=.8, zorder=0)
axes[0].legend(handles=[Patch(color="#b03a2e", label="p < 0.05, depth control clean"),
                        Patch(color="#d6a2a2", label="p < 0.05, depth control also significant"),
                        Patch(color="#aab7c4", label="not significant")],
               frameon=False, fontsize=7.8, loc="lower left")
fig.suptitle("Figure 1 — Co-localization measured on the continuous Gi$^*$ field: correlation "
             "between two fields across every cell in a section.\nNo threshold, no zone, no "
             "per-cell multiple testing. One value per animal; exact relabeling.",
             fontsize=10.2, fontweight="bold", y=1.06, x=0.005, ha="left")
fig.tight_layout(); fig.savefig(FIG/"F1_continuous_colocalization.png"); plt.show()
# %%
# ---- F2: does the answer depend on where the cut goes? ---------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.6), sharex=True)
QS = [0.025, 0.05, 0.10, 0.20]
for i, site in enumerate(["Tu1", "Tu2"]):
    for j, prog in enumerate(["MHC-II", "cytotoxic", "IFN-γ"]):
        ax = axes[i, j]
        for ref, c, mk in [("CD73", "#b03a2e", "o"), ("depth", "#7f8c8d", "s")]:
            d = SW[(SW.site == site) & (SW.program == prog) & (SW.ref == ref)].sort_values("q")
            ax.plot(range(len(d)), d["diff"], color=c, marker=mk, ms=6, lw=1.6,
                    label=("CD73-cold zone" if ref == "CD73" else "depth-cold zone (control)"))
            for k, (_, r_) in enumerate(d.iterrows()):
                if r_.p < .05:
                    ax.scatter([k], [r_["diff"]], s=150, facecolor="none", ec=c, lw=1.6, zorder=4)
        ax.axhline(0, color="#1b2631", lw=.8, ls=":")
        ax.set_xticks(range(len(QS))); ax.set_xticklabels([f"{int(q*100)}%" for q in QS])
        ax.set_title(f"{site} · {prog}", loc="left", fontsize=9)
        if j == 0: ax.set_ylabel("PSCA − TAG72\n(fold-over-chance overlap)", fontsize=8.5)
        if i == 1: ax.set_xlabel("zone size (quantile cut)", fontsize=8.5)
axes[0, 0].legend(frameon=False, fontsize=7.6, loc="upper right")
fig.suptitle("Figure 2 — The 5% cut is a definition, so: does the answer move when the cut "
             "moves?  Ringed points are p < 0.05.\nMHC-II and cytotoxic hold at every "
             "threshold; IFN-γ is null at every threshold; the Tu1 control creeps up as the "
             "zone widens.",
             fontsize=10.2, fontweight="bold", y=1.04, x=0.005, ha="left")
fig.tight_layout(); fig.savefig(FIG/"F2_threshold_sweep.png"); plt.show()

# %%
# ---- F3: the Tu1 CD73 story figure ----------------------------------------------------------
# Palette matches the presentation deck: PSCA #eb6834, TAG72 #2a78d6, untreated grey.
# Open marker = no RT, filled = RT.
C_P, C_T, C_N = "#eb6834", "#2a78d6", "#9aa0a6"
ARMSTY = {"CyPSCA": (C_P, "none"), "RTCyPSCA": (C_P, C_P),
          "CyT72": (C_T, "none"), "RTCyT72": (C_T, C_T)}
ORD = ["CyPSCA", "RTCyPSCA", "CyT72", "RTCyT72"]

# the same pooled RT test at Tu2, for the site-specificity panel
T2 = SEC[SEC.tumor_loc == "2"]
COMP2 = T2[T2.c2l_consolidated.isin(MYE)].groupby(["condition", "animal_true"],
                                                  as_index=False)[RCOLS].mean()
c2 = {ARMS[c]: g.g_Nt5e_rel.to_numpy() for c, g in COMP2.groupby("condition") if c in ARMS}
tu2_est, tu2_p, _ = exact_pooled([(c2[(1, 1)], c2[(1, 0)]), (c2[(0, 1)], c2[(0, 0)])])
print(f"Tu2 pooled RT effect on relative myeloid CD73: {tu2_est:+.2f}, p {tu2_p:.4f}")

fig = plt.figure(figsize=(13.4, 8.0))
gs = fig.add_gridspec(2, 3, hspace=.46, wspace=.33)
rng_ = np.random.default_rng(0)

# --- A: per-animal levels by arm
ax = fig.add_subplot(gs[0, 0])
for i_, c in enumerate(ORD):
    v = COMP[COMP.condition == c].g_Nt5e_rel.to_numpy()
    ec, fc = ARMSTY[c]
    ax.scatter(np.full(len(v), i_) + (rng_.random(len(v)) - .5) * .20, v, s=62,
               facecolor=fc, edgecolor=ec, lw=1.4, zorder=3)
    ax.plot([i_ - .26, i_ + .26], [v.mean()] * 2, color=ec, lw=2.8, zorder=4)
for a_, b_, c in [(0, 1, C_P), (2, 3, C_T)]:
    ya = COMP[COMP.condition == ORD[a_]].g_Nt5e_rel.mean()
    yb = COMP[COMP.condition == ORD[b_]].g_Nt5e_rel.mean()
    ax.annotate("", xy=(b_, yb), xytext=(a_, ya),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8, shrinkA=6, shrinkB=6))
    ax.text((a_ + b_) / 2, (ya + yb) / 2 + .018, f"{yb-ya:+.2f}", ha="center", fontsize=8,
            color=c, fontweight="bold")
ax.axhline(0, color="#c8d0d6", lw=.9, ls=":")
ax.set_xticks(range(4)); ax.set_xticklabels([PRETTY[c] for c in ORD], rotation=18, ha="right", fontsize=8.6)
ax.set_ylabel("myeloid CD73, relative to the rest\nof the same section (SD)", fontsize=8.6)
ax.set_title("A   RT animals sit lower in both\n      CAR backgrounds, at Tu1",
             loc="left", fontsize=9.8, linespacing=1.45)
ax.set_ylim(COMP.g_Nt5e_rel.min() - .10, .055)
ax.text(1.5, .028, f"pooled RT effect −0.16, p = {CD73T.p_rt_pooled.iloc[0]:.4f}  "
        f"(see Fig 4D before quoting this)", ha="center", fontsize=7.8, color="#1b2631")

# --- B: per myeloid population
ax = fig.add_subplot(gs[0, 1])
d = pd.DataFrame(perpop).set_index("cell_type").loc[MYE]
y = np.arange(len(d))[::-1]
ax.scatter(d.rt_psca, y + .16, s=85, facecolor=C_P, edgecolor=C_P, lw=1.2, label="PSCA background", zorder=3)
ax.scatter(d.rt_tag, y - .16, s=85, facecolor=C_T, edgecolor=C_T, lw=1.2, label="TAG72 background", zorder=3)
ax.axvline(0, color="#1b2631", lw=1.0)
ax.set_yticks(y); ax.set_yticklabels(["M1-like Mac", "M2-like Mac", "Classical Mono", "cDC"], fontsize=8.6)
ax.set_xlabel("RT effect on relative CD73 (SD)", fontsize=8.6)
ax.set_xlim(-.52, .18)
ax.set_title("B   7 of 8 population × background\n      combinations go down",
             loc="left", fontsize=9.8, linespacing=1.45)
ax.legend(frameon=False, fontsize=7.8, loc="upper left", bbox_to_anchor=(.0, 1.0))
ax.grid(axis="y", color="#f2f5f7", lw=.9, zorder=0)

# --- C: readout specificity
ax = fig.add_subplot(gs[0, 2])
d = CD73T.set_index("readout")
y = np.arange(len(d))[::-1]
col = ["#b03a2e" if p < .05 else ("#6b7780" if "CONTROL" in n else "#c3ccd3")
       for n, p in zip(d.index, d.p_rt_pooled)]
ax.scatter(d.rt_pooled, y, s=95, c=col, ec="white", lw=.8, zorder=3)
for yy, e, p in zip(y, d.rt_pooled, d.p_rt_pooled):
    side = 1 if e >= 0 else -1
    ax.text(e + side * .016, yy, f"p {p:.3f}", va="center", ha="left" if side > 0 else "right",
            fontsize=7.3, color="#1b2631" if p < .05 else "#7f8c8d")
ax.axvline(0, color="#1b2631", lw=1.0)
ax.set_yticks(y); ax.set_yticklabels([n.replace("  <- CONTROL", "  (control)") for n in d.index], fontsize=8.1)
ax.set_xlim(-.46, .30); ax.set_xlabel("pooled RT effect at Tu1 (SD)", fontsize=8.6)
ax.set_title("C   Of 7 myeloid readouts, only CD73\n      moves — and depth does not",
             loc="left", fontsize=9.8, linespacing=1.45)
ax.grid(axis="y", color="#f2f5f7", lw=.9, zorder=0)

# --- D: it is not the depth shift
ax = fig.add_subplot(gs[1, 0])
for c in ORD:
    g = COMP[COMP.condition == c]
    ec, fc = ARMSTY[c]
    ax.scatter(g.depth_rel, g.g_Nt5e_rel, s=72, facecolor=fc, edgecolor=ec, lw=1.5, zorder=3)
xs = np.linspace(COMP.depth_rel.min(), COMP.depth_rel.max(), 50)
ax.plot(xs, np.polyval(np.polyfit(COMP.depth_rel, COMP.g_Nt5e_rel, 1), xs),
        color="#7f8c8d", lw=1.3, ls="--", zorder=2)
ax.set_xlabel("myeloid sequencing depth,\nrelative to the section (SD)", fontsize=8.6)
ax.set_ylabel("myeloid CD73, relative (SD)", fontsize=8.6)
ax.set_title(f"D   The RT drop is not the depth shift\n      (r = "
             f"{np.corrcoef(COMP.depth_rel, COMP.g_Nt5e_rel)[0,1]:+.2f}; depth-adjusted p = {pp2:.3f})",
             loc="left", fontsize=9.8, linespacing=1.45)
ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc="none", mec=C_P, mew=1.5, label="PSCA, no RT"),
                   plt.Line2D([], [], marker="o", ls="", color=C_P, label="PSCA + RT"),
                   plt.Line2D([], [], marker="o", ls="", mfc="none", mec=C_T, mew=1.5, label="TAG72, no RT"),
                   plt.Line2D([], [], marker="o", ls="", color=C_T, label="TAG72 + RT")],
          frameon=False, fontsize=7.6, loc="upper left", ncol=2, handletextpad=.2, columnspacing=.8)

# --- E: site specificity
ax = fig.add_subplot(gs[1, 1])
sites = [("Tu1  (irradiated)", float(CD73T.rt_pooled.iloc[0]), float(CD73T.p_rt_pooled.iloc[0])),
         ("Tu2  (abscopal)", float(tu2_est), float(tu2_p))]
y = np.arange(len(sites))[::-1]
ax.barh(y, [s[1] for s in sites], height=.42,
        color=["#b03a2e" if s[2] < .05 else "#c3ccd3" for s in sites])
for yy, (lab, e, p) in zip(y, sites):
    ax.text(e - .012, yy, f"{e:+.2f}   p {p:.3f}", va="center", ha="right", fontsize=8.4,
            color="white" if p < .05 else "#1b2631", fontweight="bold" if p < .05 else "normal")
ax.axvline(0, color="#1b2631", lw=1.0)
ax.set_yticks(y); ax.set_yticklabels([s[0] for s in sites], fontsize=8.8)
ax.set_xlim(-.30, .06); ax.set_xlabel("pooled RT effect on relative myeloid CD73 (SD)", fontsize=8.6)
ax.set_title("E   Only at the irradiated tumor\n      (Tu2 is 2 v 4 animals — underpowered)",
             loc="left", fontsize=9.8, linespacing=1.45)

# --- F: what the claim is and is not
ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
ax.text(0, 1.0, "F   How far this goes", fontsize=9.8, fontweight="bold",
        va="top", transform=ax.transAxes)
lines = [
    ("#1a7f37", "CONSISTENT",
     "In the PSCA background every way of measuring it\npoints the same way at Tu1: relative score \u22120.13,\ntop-quartile count \u22124.1 pp, detection ratio \u22120.09."),
    ("#b8860b", "UNDERPOWERED",
     "No single-background test reaches 0.05 (PSCA 0.114,\nTAG72 0.100 \u2014 the floor at 3v2). The pooled\np = 0.0086 leans on the TAG72 stratum. See Fig 4D."),
    ("#a11b1b", "NOT ESTABLISHED",
     "Whether it is CAR-specific. The TAG72 no-RT baseline\nis 2 shallow sections with 10% Nt5e detection against\n~36% elsewhere, so that arm cannot arbitrate CAR \u00d7 RT."),
    ("#1b2631", "BOTTOM LINE",
     "Supportive of the single-cell result, not independent\nvalidation of it. Quote the direction and the PSCA\nnumbers; do not quote the pooled p as confirmation."),
]
yy = 0.90
for col, tag, body in lines:
    ax.text(0, yy, tag, fontsize=8.0, fontweight="bold", color=col, va="top", transform=ax.transAxes)
    ax.text(0, yy - .050, body, fontsize=7.3, color="#1b2631", va="top", transform=ax.transAxes,
            linespacing=1.5)
    yy -= .050 + .050 * (body.count(chr(10)) + 1) + .040

fig.suptitle("Figure 3 — Testing the single-cell result spatially: does RT lower myeloid CD73 "
             "at the irradiated tumor?\n"
             "Readout: CD73 expression in myeloid cells relative to the rest of the same "
             "section, depth-regressed within section. One point per mouse.",
             fontsize=10.8, fontweight="bold", y=1.035, x=0.005, ha="left", linespacing=1.5)
fig.savefig(FIG/"F3_tu1_cd73.png"); plt.show()
print("figures written to", FIG)


# %%
# ---- F4: three assumption-light robustness views ---------------------------------------------
# CD73 is a sparse gene, so its per-cell score is zero-inflated and density / ECDF views are
# dominated by the detection spike rather than by the 0.16 SD mean shift. These three readouts
# make progressively weaker assumptions instead.
CELLS["detected"] = (CELLS.g_Nt5e > 0).astype("float32")
BASE = pd.concat([CELLS[["tissue", "c2l_consolidated", "detected", "g_Nt5e"]].reset_index(drop=True),
                  pd.Series(rel["g_Nt5e_rel"], name="g_Nt5e_rel")], axis=1)
# threshold from ALL cells in the section, not just myeloid - otherwise the count is 25% by
# construction
thr = BASE.groupby("tissue", observed=True).g_Nt5e_rel.transform(lambda v: v.quantile(.75))
BASE["in_top_q"] = (BASE.g_Nt5e_rel > thr).astype("float32")
BASE["sec_det"] = BASE.groupby("tissue", observed=True).detected.transform("mean")
MB = BASE[BASE.c2l_consolidated.isin(MYE)].merge(
    MAN[["tissue", "condition", "tumor_loc", "animal_true"]], on="tissue")
MB = MB[(MB.tumor_loc == "1") & MB.condition.isin(ORD)]
AB = MB.groupby(["condition", "animal_true"], as_index=False).agg(
    top_q=("in_top_q", "mean"), det=("detected", "mean"), sec_det=("sec_det", "mean"))
AB["det_ratio"] = AB.det / AB.sec_det

def pooled_of(col, df=AB):
    return exact_pooled([(df[df.condition == "RTCyPSCA"][col].to_numpy(),
                          df[df.condition == "CyPSCA"][col].to_numpy()),
                         (df[df.condition == "RTCyT72"][col].to_numpy(),
                          df[df.condition == "CyT72"][col].to_numpy())])

fig, axes = plt.subplots(1, 4, figsize=(17.4, 4.6), gridspec_kw=dict(wspace=.46))

def armdots(ax, df, col, scale=1.0):
    for i_, arm in enumerate(ORD):
        v = df[df.condition == arm][col].to_numpy() * scale
        ec, fc = ARMSTY[arm]
        ax.scatter(np.full(len(v), i_) + (rng_.random(len(v)) - .5) * .18, v, s=62,
                   facecolor=fc, edgecolor=ec, lw=1.4, zorder=3)
        ax.plot([i_ - .26, i_ + .26], [v.mean()] * 2, color=ec, lw=2.6, zorder=4)
    ax.set_xticks(range(4))
    ax.set_xticklabels([PRETTY[c] for c in ORD], rotation=18, ha="right", fontsize=8.4)

ax = axes[0]
e1, p1, _ = pooled_of("top_q")
armdots(ax, AB, "top_q", 100)
ax.axhline(25, color="#c8d0d6", lw=.9, ls=":")
ax.text(3.45, 25.3, "section-wide\nrate", fontsize=7, color="#95a5a6", ha="right")
ax.set_ylabel("% of myeloid cells in the section's\ntop CD73 quartile (all cell types)", fontsize=8.5)
ax.set_title(f"A   As a plain count, no score averaging\n      pooled RT {e1*100:+.1f} pp, "
             f"p = {p1:.4f}", loc="left", fontsize=9.8, linespacing=1.45)

ax = axes[1]
e2, p2, _ = pooled_of("det_ratio")
armdots(ax, AB, "det_ratio")
ax.axhline(1, color="#c8d0d6", lw=.9, ls=":")
ax.set_ylabel("myeloid Nt5e detection rate ÷\nsection detection rate", fontsize=8.5)
ax.set_title(f"B   As detection only, no expression level\n      pooled RT {e2:+.3f}, "
             f"p = {p2:.4f}", loc="left", fontsize=9.8, linespacing=1.45)

ax = axes[2]
loo = []
for drop in COMP.animal_true:
    d = COMP[COMP.animal_true != drop]
    try:
        e3, p3, _ = exact_pooled([(d[d.condition == "RTCyPSCA"].g_Nt5e_rel.to_numpy(),
                                   d[d.condition == "CyPSCA"].g_Nt5e_rel.to_numpy()),
                                  (d[d.condition == "RTCyT72"].g_Nt5e_rel.to_numpy(),
                                   d[d.condition == "CyT72"].g_Nt5e_rel.to_numpy())])
        loo.append(dict(dropped=drop, est=e3, p=p3))
    except Exception: pass
LOO = pd.DataFrame(loo); LOO.to_csv(OUT/"S4_leave_one_mouse_out.csv", index=False)
y = np.arange(len(LOO))[::-1]
ax.scatter(LOO.est, y, s=70, c=["#b03a2e" if q < .05 else "#c3ccd3" for q in LOO.p],
           ec="white", lw=.7, zorder=3)
ax.axvline(float(CD73T.rt_pooled.iloc[0]), color="#1b2631", lw=1.2, ls="--")
ax.axvline(0, color="#95a5a6", lw=.9)
for yy, q in zip(y, LOO.p):
    ax.text(0.012, yy, f"p {q:.3f}", va="center", fontsize=7.1,
            color="#1b2631" if q < .05 else "#7f8c8d")
ax.set_yticks(y); ax.set_yticklabels(LOO.dropped, fontsize=7.2)
ax.set_xlim(-.30, .10); ax.set_xlabel("pooled RT effect with that mouse removed (SD)", fontsize=8.5)
ax.set_title(f"C   Leave one mouse out — "
             f"{int((LOO.p<.05).sum())}/{len(LOO)} still p < 0.05,\n      0/{len(LOO)} change sign",
             loc="left", fontsize=9.8, linespacing=1.45)
# D: the weak point - the TAG72 no-RT baseline is two unusually shallow sections
ax = axes[3]
det = MB.groupby(["condition", "animal_true"], as_index=False).agg(
    det=("detected", "mean"), n=("detected", "size"))
for i_, arm in enumerate(ORD):
    v = det[det.condition == arm].det.to_numpy() * 100
    ec, fc = ARMSTY[arm]
    ax.scatter(np.full(len(v), i_) + (rng_.random(len(v)) - .5) * .18, v, s=62,
               facecolor=fc, edgecolor=ec, lw=1.4, zorder=3)
    ax.plot([i_ - .26, i_ + .26], [v.mean()] * 2, color=ec, lw=2.6, zorder=4)
ax.set_xticks(range(4)); ax.set_xticklabels([PRETTY[c] for c in ORD], rotation=18, ha="right", fontsize=8.4)
ax.set_ylabel("% of myeloid cells with any\nNt5e transcript", fontsize=8.5)
ax.set_title("D   The weak point: the TAG72 no-RT\n      baseline is 2 shallow sections",
             loc="left", fontsize=9.8, linespacing=1.45, color="#a11b1b")
ax.annotate("median UMI 316 and 581,\nthe two shallowest at Tu1", xy=(2, 12), xytext=(1.25, 22),
            fontsize=7.2, color="#a11b1b", ha="center",
            arrowprops=dict(arrowstyle="->", color="#a11b1b", lw=1.0))

fig.suptitle("Figure 4 — Robustness of the RT effect on myeloid CD73 at Tu1, and where it "
             "breaks down.\nA and B weaken the readout; C drops one mouse at a time; D shows "
             "why A and B are unreliable here.",
             fontsize=10.5, fontweight="bold", y=1.07, x=0.005, ha="left", linespacing=1.5)
fig.savefig(FIG/"F4_cd73_robustness.png"); plt.show()
print(f"\nA: top-quartile count  {e1*100:+.2f} pp, p {p1:.4f}")
print(f"B: detection ratio     {e2:+.4f}, p {p2:.4f}")
print(f"C: leave-one-out       est range {LOO.est.min():+.3f} to {LOO.est.max():+.3f}, "
      f"p range {LOO.p.min():.4f} to {LOO.p.max():.4f}")
print("figures:", sorted(f.name for f in FIG.glob("*.png")))


# %% [markdown]
# **Read — the honest standing of this result.**
#
# * **Direction reproduces, in the background that can carry it.** In the PSCA background every
#   way of measuring it at Tu1 points down: relative score −0.13, top-quartile count −4.1 pp,
#   detection ratio −0.09. Leave-one-mouse-out never flips the sign (13/13) and the pooled test
#   stays below 0.05 in all 13 refits.
# * **No single-background test clears 0.05.** PSCA 0.114, TAG72 0.100 — and 0.100 is the floor
#   at 3 v 2, so that arm could not have cleared it however large the effect.
# * **The pooled p = 0.0086 should not be quoted as confirmation.** Half of it comes from the
#   TAG72 stratum, whose no-RT baseline is two sections with median UMI 316 and 581 — the two
#   shallowest at Tu1 — and 10.4% `Nt5e` detection in myeloid cells against ~36% in every other
#   arm. Figure 4A and 4B show the consequence: when the readout is weakened to a count or to
#   detection alone, the TAG72 contrast reverses (+12.7 pp) while PSCA stays negative (−4.1 pp).
# * **So CAR-specificity cannot be decided here.** Earlier in this work I described the spatial
#   result as "an RT main effect rather than a CAR × RT interaction". That was wrong: the TAG72
#   arm is not good enough to establish either. The correct statement is that the spatial data
#   are **consistent with** the single-cell CD73 finding in the PSCA background and **silent** on
#   whether it is CAR-specific.
# * **It is specific to CD73 among the readouts tested** (Figure 3C): CD39, CD38, CD203a, the
#   MHC-II module, Cd74 and the IFN-γ module are all flat, and so is the depth control.
#
# **How to write it:** *"Spatially, myeloid CD73 at the irradiated tumor is lower in
# RT-treated animals in both CAR backgrounds, measured against each section's own background
# (PSCA −0.13, TAG72 −0.18; pooled p 0.0086, 0.014 after depth adjustment). The effect is
# consistent in direction across populations and readouts but underpowered in each stratum
# alone, and the TAG72 baseline is only two shallow sections — so this supports the single-cell
# result rather than independently confirming it."*

# %% [markdown]
# ## S7 - What changes, in one place
#
# | | before this stage | after |
# |---|---|---|
# | FDR on Gi\* | computed, reported, never used to define a zone | **removed** — Gi\* is a measurement, not a test |
# | primary co-localization statistic | Jaccard of two 5% zones | **correlation of the two continuous fields** |
# | the 5% zone | the analysis | kept **only** for composition, distance and figures |
# | CD73 / MHC-II dissociation | significant at Tu1 and Tu2 | **Tu2 only.** At Tu1 the continuous test is null (p 0.852) and the depth control is significant (p 0.009) |
# | strongest spatial claim | CD73-cold territory | **PSCA couples MHC-II, cytotoxic and IFN-γ territory** (Tu2, p 0.002 / 0.011, controls clean) |
# | CD38 | no spatial support | **PSCA separates CD73 and CD38 territory at Tu1** (p 0.009, controls clean) |
# | M1-like in zones | OR 19.0 (MHC-II), 0.20 (CD73-hot) | **13.3 and 0.09** after removing zero-cell rows |
# | RT+PSCA in the cold-zone table | bolded as a finding | **not a finding** — never tested, and inflated by two sections of one mouse |
# | single-cell CD73 at Tu1 | untested spatially | **consistent in direction, not independently confirmed** |
#
# ### Still open
#
# * Tu1 is unresolved for the CD73 dissociation: zone and continuous tests disagree and the
#   depth control is unclean. Tu2 is the site to quote.
# * `CyT72` at Tu1 is two shallow sections. Any Tu1 claim that leans on the TAG72 baseline
#   inherits that, not just this one.
# * The CD73 field's own depth association differs by arm at Tu2 (p 0.019). Every CD73 claim
#   still carries that caveat.
