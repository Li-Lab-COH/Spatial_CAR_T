# %% [markdown]
# # 03 - Getis-Ord Gi* functional hotspots
#
# Stage 03. Reads `qc/cell_table.parquet`; never touches the zarr store.
#
# **Gi\* implementation.** The project's own, ported inline from
# `code/Spatial_Org_Analysis/gistar_utils.py::calc_getis_ord_gi_star`: binary k-nearest-neighbour
# weights with self included (so Gi\*, not Gi), z-scored against the section's own mean and
# variance, BH-FDR on each tail separately. **Not PySAL.** The coordinate helper in that module
# is deliberately NOT used - its default applies a hires scale, which is the 4-5x bug.
#
# **Gi\* is not a gene-hotspot detector.** It is local autocorrelation of whatever field it is
# handed. Feeding it raw 0/1/2 single-cell counts would mostly localise sequencing depth and cell
# density, so every field here is built first, on tiles, and every output records which field and
# which neighbourhood produced it.
#
# **Three distinct readouts, never conflated** (the planning doc is explicit about this):
# `*_density` = producer cells per mm2; `*_mean` = mean expression among the producing cell type;
# `*_score` = module score. A hotspot of one is not a hotspot of another.
#
# **Circularity rule.** A hotspot is the *result*. Never test the variable that built a hotspot
# for enrichment inside it. Cross-field tests belong in stage 05.
#
# **Scale.** Fields are built at 25, 50 and 100 um. A finding that survives all three is robust;
# one that appears at a single scale is scale-specific and is labelled so.
#
# Outputs: `tiles/tile_fields_{scale}um.parquet`, `hotspots/gistar_per_tile.parquet`,
# `hotspots/hotspot_summary.csv`, `hotspots/hotspot_effects.csv`, `figures/F03_*`,
# `_state/03_done.json`.

# %%
import warnings; warnings.filterwarnings("ignore")
import itertools, json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import norm
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests
import matplotlib as mpl, matplotlib.pyplot as plt

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
OUT = PROJ/"results/rt_advantage/spatial_validation"
QC, TILES, HOT, FIG, STATE = OUT/"qc", OUT/"tiles", OUT/"hotspots", OUT/"figures", OUT/"_state"
for d in (TILES, HOT, FIG, STATE): d.mkdir(parents=True, exist_ok=True)
S0 = json.loads((STATE/"00_done.json").read_text())

SCALES_UM = [25.0, 50.0, 100.0]
PRIMARY_SCALE = 50.0
K_NN = 8                 # Gi* neighbourhood: 8 nearest tiles. At 50 um that is ~a 150 um window.
MIN_CELLS_TILE = 5       # a tile with fewer cells carries no usable field value
MIN_TILES = 200          # sections with fewer usable tiles are skipped for that scale

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_PSCA, C_TAG72, C_NOTX, VIOLET = "#eb6834", "#2a78d6", "#898781", "#5342ba"
mpl.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "axes.titlesize": 11,
                     "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 8.8, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
                     "savefig.facecolor": "white", "pdf.fonttype": 42, "savefig.dpi": 300})
ARMS4 = ["CyPSCA", "RTCyPSCA", "CyT72", "RTCyT72"]
ARM_SHORT = {"CyPSCA": "PSCA", "RTCyPSCA": "PSCA\n+ RT", "CyT72": "TAG72", "RTCyT72": "TAG72\n+ RT", "NoTx": "untreated"}
CAR_OF = {"CyPSCA": "PSCA", "RTCyPSCA": "PSCA", "CyT72": "TAG72", "RTCyT72": "TAG72", "NoTx": "none"}
RT_OF = {"CyPSCA": False, "RTCyPSCA": True, "CyT72": False, "RTCyT72": True, "NoTx": False}
CAR_COL = {"PSCA": C_PSCA, "TAG72": C_TAG72, "none": C_NOTX}


def fmt_p(p):
    if p is None or not np.isfinite(p): return "n/a"
    return "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")


# ---- Gi*: ported verbatim in behaviour from Spatial_Org_Analysis/gistar_utils.py ----
def calc_getis_ord_gi_star(coords_um, values, k=K_NN):
    """Getis-Ord Gi* with binary kNN weights, self included.
    Positive z = local high-value clustering; negative z = local low-value clustering.
    Returns (z, q_hot, q_cold) with BH-FDR applied to each tail separately."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < k + 2:
        raise ValueError(f"not enough units for k={k}: n={n}")
    if np.nanstd(values) == 0:
        nan = np.full(n, np.nan)
        return nan, nan.copy(), nan.copy()
    n_neighbors = min(k + 1, n)                      # k + 1 because self is included
    nn = NearestNeighbors(n_neighbors=n_neighbors).fit(coords_um)
    _, idx = nn.kneighbors(coords_um)
    local_sum = values[idx].sum(axis=1)
    xbar, s = values.mean(), values.std(ddof=0)
    sum_w = idx.shape[1]
    sum_w2 = sum_w                                   # binary weights: w^2 == w
    denom = s * np.sqrt((n * sum_w2 - sum_w ** 2) / (n - 1))
    z = (local_sum - xbar * sum_w) / denom
    q_hot = multipletests(norm.sf(z), method="fdr_bh")[1]
    q_cold = multipletests(norm.cdf(z), method="fdr_bh")[1]
    return z, q_hot, q_cold

# ---- exact-relabelling engine (identical to rtAdvantage/specificCellTypeAnalysis) ----
# The replicate is the tumour section (one mouse x one site), never the cell. With 3-4 sections
# per arm x site the smallest two-sided p a single stratum can return is 2/C(n,k); two pooled
# strata of 3 v 3 give 400 relabellings and floor at 0.005. Welch t is NOT used: at this n it
# returns p < 0.05 where the distribution-free test cannot.
EFFECTS = {
    "RT Tu1":   [("PSCA", ("RTCyPSCA", "CyPSCA", "1")), ("TAG72", ("RTCyT72", "CyT72", "1"))],
    "RT Tu2":   [("PSCA", ("RTCyPSCA", "CyPSCA", "2")), ("TAG72", ("RTCyT72", "CyT72", "2"))],
    "PSCA Tu1": [("no RT", ("CyPSCA", "CyT72", "1")), ("RT", ("RTCyPSCA", "RTCyT72", "1"))],
    "PSCA Tu2": [("no RT", ("CyPSCA", "CyT72", "2")), ("RT", ("RTCyPSCA", "RTCyT72", "2"))],
}


def _ab(df, value_col, A, B, site):
    d = df[(df.tumor_loc == site) & df.condition.isin([A, B])]
    a = d.loc[d.condition == A, value_col].dropna().to_numpy(float)
    b = d.loc[d.condition == B, value_col].dropna().to_numpy(float)
    return (a, b) if len(a) >= 2 and len(b) >= 2 else None


def _rnull(a, b, rank=False, shift=0.0):
    """Exact relabelling null for mean(a - shift) - mean(b); observed value first."""
    x = np.r_[np.asarray(a, float) - shift, np.asarray(b, float)]
    if rank: x = stats.rankdata(x)
    k, n = len(a), len(a) + len(b); ar = np.arange(n)
    combs = list(itertools.combinations(range(n), k))
    vals = np.array([x[np.isin(ar, c)].mean() - x[~np.isin(ar, c)].mean() for c in combs])
    i0 = combs.index(tuple(range(k)))
    return np.r_[vals[i0], np.delete(vals, i0)]


def _rnull_aff(a, b):
    """(vals, coef): the null under shift d is vals + d * coef. Lets the CI be swept vectorised."""
    y = np.r_[np.asarray(a, float), np.asarray(b, float)]
    k, n = len(a), len(a) + len(b); m = n - k; ar = np.arange(n)
    combs = list(itertools.combinations(range(n), k))
    vals = np.empty(len(combs)); coef = np.empty(len(combs))
    for i, c in enumerate(combs):
        msk = np.isin(ar, c)
        vals[i] = y[msk].mean() - y[~msk].mean()
        j = sum(1 for q in c if q < k)
        coef[i] = -(j / k - (k - j) / m)
    i0 = combs.index(tuple(range(k)))
    o = np.r_[i0, np.delete(np.arange(len(combs)), i0)]
    return vals[o], coef[o]


def _p(null): return float(np.mean(np.abs(null) >= abs(null[0]) - 1e-12))


def _comb(nulls, how="mean"):
    out = nulls[0]
    for k, nb in enumerate(nulls[1:], start=2):
        out = (((out[:, None] * (k - 1) + nb[None, :]) / k).ravel() if how == "mean"
               else (out[:, None] - nb[None, :]).ravel())
    return out


def _comb_aff(pairs):
    V, C = pairs[0]
    for k, (vb, cb) in enumerate(pairs[1:], start=2):
        V = ((V[:, None] * (k - 1) + vb[None, :]) / k).ravel()
        C = ((C[:, None] * (k - 1) + cb[None, :]) / k).ravel()
    return V, C


def _invert(V, C, alpha=0.05, grid=1501):
    """95% CI by inverting the permutation test. NaN when the floor exceeds alpha."""
    if 2.0 / len(V) > alpha: return np.nan, np.nan
    est = V[0]; sp = max(np.abs(V).max(), abs(est)) * 3 + 1e-9
    ds = np.linspace(est - sp, est + sp, grid)
    S = V[None, :] + ds[:, None] * C[None, :]
    ok = ds[(np.abs(S) >= np.abs(S[:, :1]) - 1e-12).mean(1) > alpha]
    if not len(ok): return np.nan, np.nan
    h = ds[1] - ds[0]
    return float(ok.min() - h / 2), float(ok.max() + h / 2)


def effect_rows(df, value_col, **keys):
    """Every contrast of the plan for one readout, as tidy rows.

    An interaction can be permuted along either factor; the two share an estimate but not a
    null and can disagree, so both p values are reported (`p` and `p_alt`)."""
    out = []
    for eff, strata in EFFECTS.items():
        cells_ = {lab: _ab(df, value_col, *cell) for lab, cell in strata}
        if all(v is None for v in cells_.values()): continue
        affs, rks, labs = {}, {}, []
        for lab, ab in cells_.items():
            if ab is None: continue
            labs.append(lab)
            affs[lab] = _rnull_aff(*ab); rks[lab] = _rnull(*ab, rank=True)
            V, C = affs[lab]
            lo, hi = _invert(V, C)
            out.append(dict(**keys, readout=value_col, effect=eff, part=lab, est=float(V[0]),
                            lo=lo, hi=hi, p=_p(V), p_rank=_p(rks[lab]), p_floor=2.0 / len(V),
                            n_a=len(ab[0]), n_b=len(ab[1])))
        if len(labs) == 2:
            V, C = _comb_aff([affs[l] for l in labs]); lo, hi = _invert(V, C)
            out.append(dict(**keys, readout=value_col, effect=eff, part="pooled", est=float(V[0]),
                            lo=lo, hi=hi, p=_p(V), p_rank=_p(_comb([rks[l] for l in labs], "mean")),
                            p_floor=2.0 / len(V), n_a=np.nan, n_b=np.nan))
            h_, l_ = (labs[1], labs[0]) if eff.startswith("PSCA") else (labs[0], labs[1])
            d0 = _comb([affs[h_][0], affs[l_][0]], "diff")
            out.append(dict(**keys, readout=value_col, effect=eff, part="CARxRT", est=float(d0[0]),
                            lo=np.nan, hi=np.nan, p=_p(d0),
                            p_rank=_p(_comb([rks[h_], rks[l_]], "diff")),
                            p_floor=2.0 / len(d0), n_a=np.nan, n_b=np.nan))
    return out


def alt_axis(rows):
    """Attach each CARxRT row's p from the other permutation axis (same estimate, other null)."""
    R = pd.DataFrame(rows)
    if R.empty: return R
    ix = R[R.part == "CARxRT"].copy()
    ix["axis_partner"] = ix.effect.map({"RT Tu1": "PSCA Tu1", "PSCA Tu1": "RT Tu1",
                                        "RT Tu2": "PSCA Tu2", "PSCA Tu2": "RT Tu2"})
    key = [c for c in R.columns if c in ("readout", "cell_type", "field", "label_set", "scale_um")]
    m = ix.merge(R[R.part == "CARxRT"][key + ["effect", "p", "p_rank"]],
                 left_on=key + ["axis_partner"], right_on=key + ["effect"],
                 suffixes=("", "_alt"), how="left")
    R = R.merge(m[key + ["effect", "p_alt", "p_rank_alt"]], on=key + ["effect"], how="left")
    R["axis_disagree"] = ((R.p < 0.05) != (R.p_alt < 0.05)) & R.p_alt.notna() & (R.part == "CARxRT")
    return R

# %% [markdown]
# ## 1. Build the tile fields
#
# Counts are aggregated inside each tile and the module score is computed from the tile
# pseudobulk, rather than scoring each ~800-UMI cell and smoothing afterwards.
#
# Module score for tile t: `S_t = sum_g w_g z_tg / sum_g |w_g|`, with `z_tg` the standardised
# log1p CP10k tile expression of gene g across that section's tiles. Only genes passing the
# stage-00 gate contribute, and the number that did is recorded per section.

# %%
cells = pd.read_parquet(QC/"cell_table.parquet")
MAN = pd.read_csv(QC/"sample_manifest.csv", dtype={"tumor_loc": str, "replicate_num": str})
MAN["animal"] = MAN.condition.astype(str) + "_m" + MAN.replicate_num.astype(str)
for c in ("tissue", "condition", "tumor_loc", "c2l_consolidated"):
    cells[c] = cells[c].astype(str)

GATE_OK = set(S0["single_gene_ok"]) | set(S0["module_only"])
MODULES = {k: [g for g in v if g in GATE_OK] for k, v in S0["modules"].items()}
ADENO = [g for g in S0["adenosine"] if g in set(S0["single_gene_ok"])]   # Enpp1 excluded by gate
MAC = ["Classical_Mono", "Nonclassical_Mono", "M1_like_Mac", "M2_like_Mac", "Intermediate_Mac"]
LYM = ["NK", "CD8_T", "NKT"]
print("module genes after gating:", {k: v for k, v in MODULES.items()})
print("adenosine genes usable alone:", ADENO, "| Enpp1 dropped:", "Enpp1" not in ADENO)

ALL_GENES = sorted({g for v in MODULES.values() for g in v} | set(ADENO))


def build_tiles(scale_um):
    """One row per occupied tile per section: cell counts, densities, mean expression in
    macrophages, and tile-pseudobulk module scores."""
    out = []
    for tis, d in cells.groupby("tissue", observed=True):
        tx = np.floor(d.x_um.to_numpy() / scale_um).astype(np.int64)
        ty = np.floor(d.y_um.to_numpy() / scale_um).astype(np.int64)
        key = pd.Series(tx.astype(np.int64) * 100003 + ty.astype(np.int64), index=d.index)
        gb = d.assign(_tx=tx, _ty=ty, _k=key.values).groupby("_k", observed=True)
        t = gb.agg(tx=("_tx", "first"), ty=("_ty", "first"), n_cells=("_tx", "size"),
                   umi=("total_umi", "sum"))
        t = t[t.n_cells >= MIN_CELLS_TILE]
        if len(t) < MIN_TILES: continue
        sel = d[d._k.isin(t.index)] if "_k" in d else d.assign(_k=key.values)
        sel = sel[sel._k.isin(t.index)]
        # cell-type densities
        ct = sel.groupby(["_k", "c2l_consolidated"], observed=True).size().unstack(fill_value=0)
        for pop, cols in [("mac", MAC), ("lym", LYM), ("NK", ["NK"]), ("CD8_T", ["CD8_T"]),
                          ("Treg", ["Treg"]), ("Cancer_cell", ["Cancer_cell"]),
                          ("M1_like_Mac", ["M1_like_Mac"]), ("M2_like_Mac", ["M2_like_Mac"])]:
            have = [c for c in cols if c in ct.columns]
            t[f"n_{pop}"] = ct[have].sum(axis=1).reindex(t.index).fillna(0) if have else 0.0
            t[f"dens_{pop}"] = t[f"n_{pop}"] / (scale_um ** 2 / 1e6)
        # tile pseudobulk of all cells, and of macrophages only
        tot = sel.groupby("_k", observed=True)[ALL_GENES].sum().reindex(t.index).fillna(0)
        cp10k = np.log1p(tot.div(t.umi.replace(0, np.nan), axis=0) * 1e4)
        macsel = sel[sel.c2l_consolidated.isin(MAC)]
        mac_tot = macsel.groupby("_k", observed=True)[ALL_GENES].sum().reindex(t.index).fillna(0)
        mac_umi = macsel.groupby("_k", observed=True).total_umi.sum().reindex(t.index).fillna(0)
        mac_cp = np.log1p(mac_tot.div(mac_umi.replace(0, np.nan), axis=0) * 1e4).fillna(0)
        for gname in ADENO:
            t[f"{gname}_all_mean"] = cp10k[gname].values
            t[f"{gname}_mac_mean"] = mac_cp[gname].values
            t[f"{gname}_pos_mac_dens"] = (macsel.assign(p=(macsel[gname] > 0).astype(float))
                                          .groupby("_k", observed=True).p.sum()
                                          .reindex(t.index).fillna(0) / (scale_um ** 2 / 1e6))
        for mod, genes in MODULES.items():
            if not genes: continue
            z = (cp10k[genes] - cp10k[genes].mean()) / cp10k[genes].std(ddof=0).replace(0, np.nan)
            t[f"{mod}_score"] = z.mean(axis=1).fillna(0).values
            zm = (mac_cp[genes] - mac_cp[genes].mean()) / mac_cp[genes].std(ddof=0).replace(0, np.nan)
            t[f"{mod}_mac_score"] = zm.mean(axis=1).fillna(0).values
            t[f"{mod}_n_genes"] = len(genes)
        t["tissue"] = tis; t["scale_um"] = scale_um
        t["x_um"] = (t.tx + 0.5) * scale_um; t["y_um"] = (t.ty + 0.5) * scale_um
        out.append(t.reset_index(drop=True))
    T = pd.concat(out, ignore_index=True)
    return T.merge(MAN[["tissue", "condition", "tumor_loc", "animal", "car", "rt", "area_mm2"]], on="tissue")


TILESETS = {}
for sc in SCALES_UM:
    t0 = time.time()
    TILESETS[sc] = build_tiles(sc)
    TILESETS[sc].to_parquet(TILES/f"tile_fields_{int(sc)}um.parquet", index=False)
    print(f"  {int(sc):>3d} um: {len(TILESETS[sc]):>8,} tiles across "
          f"{TILESETS[sc].tissue.nunique()} sections  ({time.time() - t0:.0f}s)")

# %% [markdown]
# ## 2. Which fields get a Gi\* map
#
# Deliberately a short list. The planning doc warns against producing dozens of Gi* maps.

# %%
FIELDS = ([f"{m}_score" for m in MODULES if MODULES[m]] +
          [f"{m}_mac_score" for m in ["MHCII", "IFN"] if MODULES.get(m)] +
          [f"{g}_mac_mean" for g in ADENO] + [f"{g}_pos_mac_dens" for g in ADENO] +
          ["dens_mac", "dens_lym", "dens_Cancer_cell"])
FIELDS = [f for f in FIELDS if f in TILESETS[PRIMARY_SCALE].columns]
KIND = {f: ("module score" if f.endswith("score") else
            "producer density" if f.endswith("dens") else
            "cell density" if f.startswith("dens_") else "mean expression") for f in FIELDS}
print(f"{len(FIELDS)} fields:")
for f in FIELDS: print(f"  {f:28s} {KIND[f]}")

# %% [markdown]
# ## 3. Gi\* per section, per field, per scale
#
# Gi* is computed within a section - never across sections, which are physically separate.

# %%
gi_rows, summ = [], []
t0 = time.time()
for sc, T in TILESETS.items():
    for tis, d in T.groupby("tissue", observed=True):
        xy = d[["x_um", "y_um"]].to_numpy()
        if len(d) < MIN_TILES: continue
        for f in FIELDS:
            v = d[f].to_numpy(float)
            if not np.isfinite(v).all() or np.nanstd(v) == 0: continue
            z, q_hot, q_cold = calc_getis_ord_gi_star(xy, v, k=K_NN)
            hot, cold = (q_hot < 0.05), (q_cold < 0.05)
            gi_rows.append(pd.DataFrame(dict(tissue=tis, scale_um=sc, field=f, tx=d.tx.values,
                                             ty=d.ty.values, x_um=d.x_um.values, y_um=d.y_um.values,
                                             value=v, z=z, q_hot=q_hot, q_cold=q_cold)))
            tile_mm2 = sc ** 2 / 1e6
            summ.append(dict(tissue=tis, scale_um=sc, field=f, kind=KIND[f], n_tiles=len(d),
                             n_hot=int(hot.sum()), n_cold=int(cold.sum()),
                             pct_hot=100 * hot.mean(), pct_cold=100 * cold.mean(),
                             hot_area_mm2=hot.sum() * tile_mm2, cold_area_mm2=cold.sum() * tile_mm2,
                             frac_area_hot=float(hot.mean()),
                             mean_in_hot=float(v[hot].mean()) if hot.any() else np.nan,
                             mean_overall=float(v.mean()), moran_like_z=float(np.nanmean(z))))
    print(f"  {int(sc)} um done ({time.time() - t0:.0f}s)")
GI = pd.concat(gi_rows, ignore_index=True)
GI.to_parquet(HOT/"gistar_per_tile.parquet", index=False)
SUM = pd.DataFrame(summ).merge(MAN[["tissue", "condition", "tumor_loc", "animal", "car", "rt"]], on="tissue")
SUM.to_csv(HOT/"hotspot_summary.csv", index=False)
print(f"\n{len(GI):,} tile-field rows | {len(SUM)} section x field x scale summaries")
print("\nmedian % of tiles called hot (q<0.05), at 50 um:")
print(SUM[SUM.scale_um == PRIMARY_SCALE].groupby("field").pct_hot.median().round(1).to_string())

# %% [markdown]
# ## 4. Treatment contrasts on hotspot extent
#
# The sample-level readout is the fraction of tissue called hot for a field. The replicate is
# the section. Both permutation axes are reported for every interaction.

# %%
eff_rows = []
for (f, sc), d in SUM.groupby(["field", "scale_um"], observed=True):
    w = d[d.condition != "NoTx"].copy()
    if w.empty: continue
    w["logit_hot"] = np.log((w.frac_area_hot + 0.01) / (1 - w.frac_area_hot + 0.01))
    for val in ("frac_area_hot", "logit_hot"):
        eff_rows += effect_rows(w, val, field=f, scale_um=sc)
HEFF = alt_axis(eff_rows)
HEFF.to_csv(HOT/"hotspot_effects.csv", index=False)
main = HEFF[(HEFF.readout == "logit_hot") & (HEFF.scale_um == PRIMARY_SCALE)
            & HEFF.part.isin(["pooled", "CARxRT"])]
hits = main[main.p < 0.05].sort_values("p")
print(f"{len(HEFF):,} effect rows; {len(hits)} at p<0.05 at {int(PRIMARY_SCALE)} um:")
cols = ["field", "effect", "part", "est", "p", "p_rank", "p_alt", "axis_disagree"]
print(hits[cols].round(3).to_string(index=False) if len(hits) else "  none")

# %% [markdown]
# ## 5. Scale robustness
#
# A hotspot effect that only exists at one tile size is scale-specific, not a tissue property.

# %%
piv = (HEFF[(HEFF.readout == "logit_hot") & HEFF.part.isin(["pooled", "CARxRT"])]
       .pivot_table(index=["field", "effect", "part"], columns="scale_um", values=["est", "p"]))
piv.columns = [f"{a}_{int(b)}um" for a, b in piv.columns]
pcols = [c for c in piv.columns if c.startswith("p_")]
ecols = [c for c in piv.columns if c.startswith("est_")]
piv["n_scales_sig"] = (piv[pcols] < 0.05).sum(axis=1)
piv["sign_consistent"] = piv[ecols].apply(lambda r: len(set(np.sign(r.dropna()))) <= 1, axis=1)
piv.reset_index().to_csv(HOT/"scale_robustness.csv")
rob = piv[(piv.n_scales_sig >= 2) & piv.sign_consistent]
print(f"effects significant at >=2 of {len(SCALES_UM)} scales with a consistent sign: {len(rob)}")
print(rob.round(3).to_string() if len(rob) else "  none")

# %% [markdown]
# ## 6. Figures

# %%
MAPF = [f for f in [f"{g}_mac_mean" for g in ADENO][:1] + ["MHCII_score", "Cytotoxic_score"] if f in FIELDS]
show = (MAN[MAN.condition != "NoTx"].sort_values(["condition", "tumor_loc"])
        .groupby(["condition", "tumor_loc"]).first().reset_index().tissue.tolist())[:8]
if MAPF and show:
    T = TILESETS[PRIMARY_SCALE]
    fig, axes = plt.subplots(len(MAPF), len(show), figsize=(2.5 * len(show), 2.7 * len(MAPF)), squeeze=False)
    fig.suptitle(f"03 - Gi* hotspots at {int(PRIMARY_SCALE)} um tiles (red = hot q<0.05, blue = cold)",
                 x=0.02, y=1.0, ha="left", fontsize=12.5, weight="bold")
    for i, f in enumerate(MAPF):
        for j, tis in enumerate(show):
            ax = axes[i][j]
            d = GI[(GI.tissue == tis) & (GI.field == f) & (GI.scale_um == PRIMARY_SCALE)]
            if d.empty: ax.axis("off"); continue
            c = np.where(d.q_hot < 0.05, 1.0, np.where(d.q_cold < 0.05, -1.0, 0.0))
            ax.scatter(d.x_um / 1000, d.y_um / 1000, c=c, cmap="coolwarm", vmin=-1.3, vmax=1.3, s=1.4, lw=0)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            if i == 0: ax.set_title(tis, fontsize=7.6, pad=3)
            if j == 0: ax.set_ylabel(f.replace("_", " "), fontsize=7.6)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    for ext in ("png", "pdf"): fig.savefig(FIG/f"F03_hotspot_maps.{ext}", bbox_inches="tight")
    plt.close(fig); print(f"wrote F03_hotspot_maps ({len(MAPF)} fields x {len(show)} sections)")

fig, ax = plt.subplots(figsize=(max(7, 0.42 * len(FIELDS)), 4.6))
d = SUM[(SUM.scale_um == PRIMARY_SCALE) & (SUM.condition != "NoTx")]
for i, f in enumerate(FIELDS):
    for site, off, mk in [("1", -0.18, "o"), ("2", 0.18, "s")]:
        y = d[(d.field == f) & (d.tumor_loc == site)].frac_area_hot * 100
        ax.scatter(np.full(len(y), i + off), y, s=26, marker=mk, facecolor="none",
                   edgecolor=VIOLET if site == "1" else "#c3c2b7", lw=1.2)
ax.set_xticks(range(len(FIELDS)))
ax.set_xticklabels([f.replace("_", " ") for f in FIELDS], rotation=45, ha="right", fontsize=7.4)
ax.set_ylabel("% of tissue called hot (q<0.05)")
ax.set_title(f"Hotspot extent per section, {int(PRIMARY_SCALE)} um tiles\n"
             "circle = irradiated (Tu1), square = abscopal (Tu2)", loc="left", fontsize=10.4, pad=10)
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
for ext in ("png", "pdf"): fig.savefig(FIG/f"F03_hotspot_extent.{ext}", bbox_inches="tight")
plt.close(fig)

# %% [markdown]
# ## 7. Save state

# %%
state = dict(stage="03", status="done", scales_um=SCALES_UM, primary_scale=PRIMARY_SCALE,
             k_nn=K_NN, min_cells_tile=MIN_CELLS_TILE, fields=FIELDS, field_kind=KIND,
             modules_used=MODULES, adenosine_used=ADENO,
             n_tiles={str(int(k)): int(len(v)) for k, v in TILESETS.items()},
             n_hits_primary=int(len(hits)), n_robust=int(len(rob)),
             gistar="project implementation (binary kNN, self included, BH-FDR per tail); not PySAL",
             outputs=["tiles/tile_fields_*um.parquet", "hotspots/gistar_per_tile.parquet",
                      "hotspots/hotspot_summary.csv", "hotspots/hotspot_effects.csv",
                      "hotspots/scale_robustness.csv", "figures/F03_hotspot_maps.png",
                      "figures/F03_hotspot_extent.png"],
             circularity_note="hotspots are the result; never test the field that built them inside them")
(STATE/"03_done.json").write_text(json.dumps(state, indent=2, default=str))

print("=" * 90); print("SUMMARY - report these back"); print("=" * 90)
print(f"tiles: " + ", ".join(f"{int(k)}um n={len(v):,}" for k, v in TILESETS.items()))
print(f"fields: {len(FIELDS)} | Gi* k={K_NN} nearest tiles, self included, BH-FDR per tail")
print(f"Enpp1 excluded by the stage-00 gate (0.8% detection); adenosine fields built from {ADENO}")
print(f"\nhotspot-extent effects at p<0.05 ({int(PRIMARY_SCALE)} um): {len(hits)}")
for _, r in hits.head(12).iterrows():
    flag = "  <-- axis-fragile" if r.axis_disagree else ""
    print(f"  {r.field:26s} {r.effect:9s} {r.part:7s} {r.est:+6.2f} p {r.p:.3f} rank {r.p_rank:.3f}{flag}")
print(f"\nsurviving >=2 scales with consistent sign: {len(rob)}")
print(f"state -> {STATE/'03_done.json'}")
print("=" * 90)
