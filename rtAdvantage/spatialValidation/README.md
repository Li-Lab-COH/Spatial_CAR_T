# Spatial validation of the macrophage / NK / adenosine findings

Tests whether the **spatial organization predicted by the single-cell claims is present**, rather
than re-deriving the same directions in spatial RNA. Hypotheses come from `rtAdvantage/`,
`mhcCytotoxExhaustion/` and `specificCellTypeAnalysis/`; nothing here is confirmatory for them.

Run order (the stage number is the execution order):

| stage | script | env | question |
|---|---|---|---|
| 00 | `00_data_annotation_QC` | `spatial_cpu_py311` | What is measurable at all? |
| 00b | `00b_pathway_scores` | `spatial_cpu_py311` | Score every cell on published pathways + the single-cell panels |
| 01 | `01_cell_composition_density` | `spatial_cpu_py311` | Densities per mm2, not percentages |
| 02 | `02_QUICHE_differential_niches` | **`venv_quiche`** | Which multicellular niches differ by treatment? |
| 03 | `03_GiStar_cell_hotzones` | `spatial_cpu_py311` | Where are the hot zones, **on segmented cells**? |
| 04 | `04_hotzone_relationships` | `spatial_cpu_py311` | What is in them, what is around them, does treatment move it? |
| 05 | `05_figures` | `spatial_cpu_py311` | Gi* z maps, overlays, gradients, composition |
| 06 | `06_depth_note` | `spatial_cpu_py311` | Settles the depth-correction bake-off |
| 07 | `07_MuSpAn_spatial_proximity` | `spatial_cpu_py311` | Cross-PCF, bivariate Moran's I |
| 07b | `07b_relay_umi_stratified` | `spatial_cpu_py311` | The relay test with sequencing depth held fixed |
| 08 | `08_key_findings` | `spatial_cpu_py311` | The three headline results, quantified |

`docs/panel_provenance.pdf` records, gene by gene, why the single-cell-derived panels are used
alongside the MSigDB pathways, and explains the depth/dropout handling from first principles.
`docs/make_panel_provenance_pdf.py` regenerates it.

**`_state/STATUS.md` in the results folder is the resume file.** It records what has run, the
settled facts, and what the next session should pick up. Read it before doing anything.

## Non-negotiables

- **um = px x 0.34, no hires scale.** `obsm['spatial']` is full-resolution pixels. The
  `px x hires_scale x 0.34` convention in `spp1Analysis/02-08` understates distance 4.2-5x and
  varies by slide. Stage 00 re-checks this against cell spacing every run.
- **`X` is log-normalised; `layers['counts']` is raw integer counts.** Detection and UMI come
  from `counts`.
- **Gi\* is the project's own implementation**, not PySAL: binary kNN weights with self included.
  Ported inline from `code/Spatial_Org_Analysis/gistar_utils.py` (`calc_getis_ord_gi_star`). Do
  not use that module's `get_tissue_coords_um`, whose default applies the wrong hires scale.
- **Gi\* runs on segmented cells, never on a tile grid.** The tile version of stage 03 is in
  `_superseded/`. It pooled twice (tiles, then tile-neighbours), it did not remove the depth
  confound it was built to remove, and its macrophage fields encoded "no macrophage in this tile"
  as "macrophages here express zero" - 73.9% of tiles at 25 um. If block pooling were acceptable
  there would have been no reason to segment cells.
- **No cell-type label may define a zone.** c2l annotation is unvalidated at protein level, so
  zones are built from expression alone and annotation enters only afterwards, as the readout.
- **A zone is the top 5% of Gi\* z within its section.** Equal-size zones across fields and
  sections, so Jaccard means the same thing everywhere (two independent 5% zones give 0.026).
  FDR flags are computed and reported but do not define zones: BH over ~65,000 autocorrelated
  cells needs the top cell to be ~20x beyond its own null, which a gene detected in 0.8% of cells
  cannot reach, so FDR gives 0.00% hot for `Cd38`, `Enpp1`, `Adora2a`, `Adora2b`.
- **Tail probabilities come from a saddlepoint approximation** (Lugannani-Rice) on each section's
  empirical CGF, not from the normal z and not from Monte Carlo. The normal approximation
  overstates `Entpd1` 20x at k=25; Monte Carlo at 200,000 draws cannot resolve below 5e-6, which
  BH over 65,000 cells needs to beat. Checked against MC where MC is valid
  (`hotspots/saddlepoint_vs_mc.csv`): log10 RMSE 0.009-0.022.
- **Scoring is `sc.tl.score_genes`** (Tirosh et al., Science 2016), applied as a streaming pass
  over the zarr because the matrix does not fit in memory. The streaming code is verified against
  `sc.tl.score_genes` itself on 120,000 cells: max abs diff 1.5e-6, r = 1.000000
  (`qc/score_validation.csv`). **No Claude-assembled gene module is ever scored without its
  published counterpart beside it.**
- **k is reported in microns, not assumed.** Median kNN radius: k=10 -> 19 um, k=25 -> 30 um,
  k=50 -> 42 um.
- **The replicate is the tumour section / mouse, never the cell.** ~3 mice per arm. A cell-level
  permutation says whether a pattern exists inside one section; it cannot create treatment
  replication.
- **Gi\* is not a gene-hotspot detector.** It is local autocorrelation of whatever field it is
  given. Every hotspot output must say which field and which neighbourhood produced it, and a
  hotspot must never be tested against the variable used to build it.
- **Do not read a single-gene zero as biological absence.** Stage 00 assigns each gene a gate
  (single-gene / module-or-tile only / do not use alone); later stages must respect it.
- **The adenosine axis is analysed gene by gene** (`Nt5e`, `Entpd1`, `Cd38`, `Enpp1`), never as
  one combined score - the single-cell work showed the enzymes sit in different macrophage states,
  and a composite is high wherever any of them is, which erases exactly that structure. A
  consensus zone (hot for >=2 of 4) is reported as a convenience, not as the primary object.
- **Every field is scored twice**, uncorrected and with log10 UMI regressed out within section,
  and `depth_log10umi` is itself run as a field. See `_state/NOTE_depth_correction.md` for the
  bake-off result and the pending decision.
- **`gene > 0` is a detection call, not a presence call.** A deeply sequenced cell detects
  everything, and depth is spatially patchy, so any two detection-defined populations co-vary in
  space for technical reasons. Stage 07's raw-cell relay numbers died of this. Any analysis built
  on detection needs either a detection-matched depth control or UMI stratification (07b), and
  preferably both.
- **Cell-type fractions are the arbiter when an expression result is depth-fragile.** A cell
  either carries a c2l label or it does not, so `pct_CD8_T` cannot be produced by depth the way a
  module score can. Where the two disagree, the label wins.

## Environments

- `spatial_cpu_py311` (py3.11): the pipeline default; also holds **muspan 1.2.5** for stage 04.
- `venv_quiche` (py3.10): holds **quiche 0.1.dev79**, spatialdata 0.4.0, squidpy 1.6.1.
  No jupyter kernel is registered for it - run it with its python directly.

## Outputs

`results/rt_advantage/spatial_validation/` -> `_state/`, `qc/`, `densities/`, `niches/`,
`hotspots/`, `figures/`. (`tiles/` belongs to the superseded tile-based stage 03.) Every statistics table carries one row per section per test
with `tissue, condition, car, rt, tumor_loc, mouse` so sample-level inference never gets mixed
with cell-level exploration.
