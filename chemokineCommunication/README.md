# Chemokine communication in IFN-γ hot zones

**Questions.** Which chemokines do IFN-γ hot zones express in each condition? Where are the cells that
respond to them? Where would the chemokines pull those cells, and do they actually gather there? What
separates RT + PSCA from PSCA alone?

Report: [`docs/Summaries/chemokine_communication_2026-12-10.pdf`](../../../docs/Summaries/chemokine_communication_2026-12-10.pdf).
Builds on the single-cell chemokine work in `code/mhcCytotoxExhaustion/04b_chemokine_axes_sc.ipynb`.

## Run order

Kernel / env `spatial_cpu_py311` (muspan 1.2.5). Results go to `results/chemokine_communication/`, figures to
`figures/chemokine_communication/`. A full run takes about 25 minutes.

| stage | what it does | time |
|---|---|---|
| `00_extract_chemokine_panel` | chemokine, receptor and lineage counts for all cells; IFN-γ score **without** chemokine genes; corrected animal ids | 35 s |
| `01_ifng_hotzones` | Gi\* hot zones (k = 25, top 5% per section), zone and tissue polygons, alternative definitions | 1 min |
| `02_chemokines_in_hotzones` | enrichment per gene, the part beyond extra myeloid cells, amounts by condition | 20 s |
| `03_receptor_map` | is each receptor measurable, who receives each family, where they sit around the zones | 1 min |
| `04_attraction_fields.py` | diffusion model: ligand field, pull, share made by hot zones, right vs wrong receptor pairs | 2 min |
| `05_muspan_domains.py` | one MuSpAn domain per family per section (256), cross-PCF, TCM | 11 min |
| `06_rt_effect_in_psca` | RT + PSCA vs PSCA, what drives it, every control | 2 min |
| `07_section_figures.py` | the all-section PDFs, deck style | 4 min |
| `08_summary_figures` | five summary charts | 10 s |
| `09_explore_a_muspan_domain` | open any saved domain and plot it | – |
| `10_cancer_marker_check.py` | is keratin the right cancer marker (single cell), a keratin-free panel, and the nest result redone with it | 1 min |

`04`, `05` and `07` use multiprocessing and must be run as scripts. The others also exist as executed
notebooks; the `.py` is the source. `05 --tcm-only` and `05 --summary` redo those parts from the saved domains.

## Figures

`figures/chemokine_communication/`, 32 pages each, ordered by condition, color scales fixed across pages:
`IFNg_hotzones_allSections.pdf`, `attraction_<FAMILY>_allSections.pdf` (8 families) and
`nests_and_killers_allSections.pdf`. Single pages are in the folders of the same name; charts in `summary/`.

## Results in brief

1. **Hot zones carry CXCL10, CXCL9, CCL5 and CCL4** beyond what their extra myeloid cells explain. CCL2, CCL7,
   CCL8, CCL12 and CXCL16 only track the myeloid cells. CXCL12, CXCL1, CXCL5 and PPBP are not enriched (CXCL2 is, weakly).
2. **The CAR sets what they carry.** PSCA zones hold 7–9x the CXCL9 of TAG72 zones, at both tumors.
3. **T, NK, CCR5+ and CCR2+ cells ring the hot zones** out to ~100–150 µm. CXCR4+ cells do not.
4. **The modeled pull points at the hot zones** for CXCR3, CCR5, CCR1 and CCR2 ligands, not for CXCL12 or the
   CXCR2 ligands.
5. **Cells sit closer to their own receptor's ligand than to other ligands** (T cells–CXCL9/10, 13 of 13 mice).
6. **RT + PSCA vs PSCA: tumor nests hold about half the NK / cytotoxic signal**, at the same tumor density and at both
   tumors. Hot zones do not change, and neither do T-cell genes or chemokines in the nests. Not seen with TAG72.

7. **The NK result does not need keratin** (stage 10). Nests redrawn with Rhox5, Lgals7, Nefl, Ibsp, Hmga2, Prkg2,
   Cdkn2b and Cenpv (chosen on single cell only) give -0.92 log2, p = 0.008. Ncr1 alone weakens to p = 0.063, and
   "more tumor-rich tissue" to p = 0.057. Prefer this panel to keratin: about 15% of keratin nests look like immune tissue.

## Rules for anyone extending this

- **Never define a hot zone with a score that contains chemokines.** Hallmark IFN-γ has seven chemokine-system genes.
- **Zone = top 5% of Gi\* z per section**, no FDR, no labels (project rule, `rtAdvantage/spatialValidation`). Every
  section has one, untreated included, so read the *amount* from the score.
- **Rates, not detection.** Gene UMIs / total UMIs summed over cells is depth-free. Anything built on `gene > 0` needs
  depth-matched control cells.
- **Mouse is the unit.** `RTCyPSCA_1_2` and `_1_5` are one mouse; use the `animal` column from stage 00.
- **Mouse pairings, not human.** Mouse CCL8 is a CCR8 agonist and does not activate CCR2. CCL12 → CCR2; CCL6 and CCL9 → CCR1.
- **Check the tumor compartment before claiming an RT effect on immune layout.** RT + PSCA sections hold more
  tumor-rich tissue. The "RT confines the signal to hot zones" result (stage 06, section 2) is robust to every zone
  definition and still vanishes in tumor-poor tissue.
- **Do not call MuSpAn 1.2.5's `topographical_correlation_map` unpatched.** It passes the wrong areas and saturates
  away from tissue edges; `05` corrects it in memory. Its cross-PCF is fine, but the default boundary is the bounding
  rectangle, which inflates g(r): always pass the tissue outline.

## Tried and dropped

- **Splitting enrichment into composition and regulation with c2l labels.** Identity genes came out 75% "regulation".
- **Share of each ligand by c2l label.** Labels are diluted by spillover; use single cell for sources.
- **`Cxcr3` transcript as the CXCR3 readout.** Mostly background, though not pure spillover as earlier concluded:
  Cxcr3+ cells carry 2.2x T-cell and 2.5x CD8 transcript. T cells stand in for it.
