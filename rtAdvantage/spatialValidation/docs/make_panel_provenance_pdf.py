"""Builds panel_provenance.pdf - why the single-cell-derived gene panels are used for spatial
scoring alongside published MSigDB pathways, and how depth is handled.

Audience: the lab, and a future methods reviewer. Every number is traceable to a notebook.
"""
from pathlib import Path
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, KeepTogether)

OUT = Path(__file__).resolve().parent / "panel_provenance.pdf"
ACC, DARK, MUT = colors.HexColor("#b03a2e"), colors.HexColor("#1b2631"), colors.HexColor("#5d6d7e")
LIGHT, BAND = colors.HexColor("#eef2f5"), colors.HexColor("#f7f9fa")

ss = getSampleStyleSheet()
S = dict(
    title=ParagraphStyle("t", parent=ss["Title"], fontSize=19, leading=23, textColor=DARK,
                         spaceAfter=2),
    sub=ParagraphStyle("s", parent=ss["Normal"], fontSize=10.5, leading=14, textColor=MUT,
                       alignment=1, spaceAfter=14),
    h1=ParagraphStyle("h1", parent=ss["Heading1"], fontSize=13.5, leading=17, textColor=ACC,
                      spaceBefore=16, spaceAfter=6),
    h2=ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11, leading=14, textColor=DARK,
                      spaceBefore=11, spaceAfter=4),
    body=ParagraphStyle("b", parent=ss["Normal"], fontSize=9.6, leading=13.6, textColor=DARK,
                        alignment=TA_JUSTIFY, spaceAfter=6),
    note=ParagraphStyle("n", parent=ss["Normal"], fontSize=8.7, leading=12, textColor=MUT,
                        spaceAfter=6, leftIndent=10),
    cell=ParagraphStyle("c", parent=ss["Normal"], fontSize=8.2, leading=10.6, textColor=DARK),
    cellb=ParagraphStyle("cb", parent=ss["Normal"], fontSize=8.2, leading=10.6, textColor=colors.white,
                         fontName="Helvetica-Bold"),
)
P = lambda t, k="body": Paragraph(t, S[k])


def tbl(header, rows, widths, align_right=()):
    data = [[Paragraph(f"<b>{h}</b>", S["cellb"]) for h in header]]
    for r in rows:
        data.append([Paragraph(str(c), S["cell"]) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    st = [("BACKGROUND", (0, 0), (-1, 0), DARK),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
          ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8d0d6"))]
    for i in range(1, len(data)):
        if i % 2 == 0: st.append(("BACKGROUND", (0, i), (-1, i), BAND))
    for c in align_right: st.append(("ALIGN", (c, 1), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(st))
    return t


def callout(title, body):
    inner = [P(f"<b>{title}</b>", "body"), P(body, "body")]
    t = Table([[inner]], colWidths=[6.9*inch], hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                           ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#aab7c4")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 8),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def footer(canv, doc):
    canv.saveState(); canv.setFont("Helvetica", 7.5); canv.setFillColor(MUT)
    canv.drawString(0.85*inch, 0.52*inch,
                    "rtAdvantage/spatialValidation - gene panel provenance")
    canv.drawRightString(7.65*inch, 0.52*inch, f"page {doc.page}")
    canv.setStrokeColor(colors.HexColor("#d5dbdf")); canv.setLineWidth(0.4)
    canv.line(0.85*inch, 0.68*inch, 7.65*inch, 0.68*inch)
    canv.restoreState()


st = []
st.append(P("Gene panel provenance for the spatial validation", "title"))
st.append(P("Why single-cell-derived panels are scored alongside published MSigDB pathways, "
            "and how sequencing depth is handled<br/>"
            "CAR-T / Myc-CaP prostate - PSCA vs TAG72, &plusmn; RT - Visium HD, 32 sections, "
            "2,088,557 segmented cells", "sub"))

st.append(P("1. What this document is for", "h1"))
st.append(P(
    "The spatial validation scores every segmented cell on a set of programs and then looks for "
    "spatial structure in those scores. Two kinds of gene set are used for that scoring: "
    "<b>published MSigDB pathways</b>, and <b>small panels derived from this project's own "
    "single-cell analyses</b>. This document records where the second kind came from, gene by "
    "gene, so that the choice can be audited rather than taken on trust. It also records the "
    "handling of sequencing depth, which is the main technical confound in the spatial data."))
st.append(P(
    "Both kinds of set are scored by the same method and reported side by side. Nothing here asks "
    "the reader to accept the custom panels <i>instead of</i> the published pathways."))

st.append(P("2. Why a custom panel is defensible here", "h1"))
st.append(P("2.1 The panels were derived on a different dataset from the one they are tested on", "h2"))
st.append(P(
    "Selecting genes from a dataset and then testing them in that same dataset is circular, and "
    "would be fatal. That is not what happens here. Every gene in these panels was selected from "
    "the <b>single-cell</b> object - a different assay, different cells, different library "
    "preparation - and is being tested in the <b>spatial</b> object. That is the ordinary "
    "structure of a validation experiment: a hypothesis formed on one dataset and evaluated on "
    "another."))
st.append(callout(
    "The claim being made",
    "The spatial analysis does not discover these programs. It asks whether programs already "
    "established in single cell have spatial structure, and where. Single cell remains the place "
    "where mechanistic statements are made; spatial supplies the tissue context."))

st.append(P("2.2 A large pathway dilutes a specific signal", "h2"))
st.append(P(
    "HALLMARK_INTERFERON_GAMMA_RESPONSE contains 188 genes, of which 180 are present in this "
    "reference. The single-cell result that motivates looking at interferon here rests on "
    "<i>Cxcl9</i>, <i>Gbp2</i>, <i>Irf1</i> and <i>Stat1</i> - four of those 188. Averaged "
    "against 184 other genes, most of them undetected at a median of 809 UMI per cell, a real "
    "effect in four genes is pulled toward zero. The custom panel is an enriched subset of the "
    "same biology, not a competing definition of it."))
st.append(P(
    "This is not a free lunch. A smaller panel is noisier per gene and more exposed to a single "
    "gene's behavior. Running both is what separates these two failure modes, and that is why "
    "both are run."))

st.append(P("2.3 A measured consequence: large sets track sequencing depth", "h2"))
st.append(P(
    "The variance in each score explained by log10 total UMI, median across 32 sections "
    "(<font face='Courier' size='8'>qc/depth_regression_fits.csv</font>):"))
st.append(tbl(["score", "genes", "r&sup2; with log UMI"],
              [["MHCI_msigdb (REACTOME class I)", "323", "0.50"],
               ["MHCII_msigdb (REACTOME class II)", "108", "0.33"],
               ["GalphaS (REACTOME)", "137", "0.17"],
               ["IFNg_msigdb (HALLMARK)", "180", "0.07"],
               ["Cytotoxic_custom", "5", "0.050"],
               ["MHCII_custom", "5", "0.050"],
               ["IFNg_custom", "8", "0.027"],
               ["SPP1_TREM2_custom", "3", "0.021"]],
              [2.9*inch, 0.8*inch, 1.5*inch], align_right=(1, 2)))
st.append(P(
    "Half the variance in the 323-gene MHC-I score is sequencing depth. The large sets behave "
    "partly as measures of total transcriptional output, which is exactly what a spatial hotspot "
    "analysis must not be reading. The small panels do not show this. That is an argument for "
    "carrying both, and for the depth handling in section 5.", "note"))

st.append(PageBreak())
st.append(P("3. Panel-by-panel provenance", "h1"))

st.append(P("3.1 Adenosine ectoenzymes - four genes, scored individually, never as one module", "h2"))
st.append(P(
    "<i>Entpd1</i> (CD39), <i>Nt5e</i> (CD73), <i>Cd38</i>, <i>Enpp1</i> (CD203a). All four are "
    "ectoenzymes acting on extracellular nucleotides. They are deliberately <b>not</b> combined "
    "into a score, for a biological reason: the single-cell result is that different macrophage "
    "subsets carry different enzymes, and a composite score is high wherever any of them is, "
    "which erases precisely that structure."))
st.append(tbl(["step", "enzyme", "top source (single cell)", "share", "state vs other macrophages"],
              [["NAD<super>+</super> &rarr; ADPR", "CD38", "SPP1-TAM", "54%", "SPP1-TAM +2.3, Apoe-high +2.1 log2"],
               ["ADPR &rarr; AMP", "CD203a / ENPP1", "SPP1-TAM", "72%", "SPP1-TAM +3.6, Apoe-high +3.2"],
               ["AMP &rarr; adenosine", "CD73 / NT5E", "<b>other TAM</b>", "43%", "Arg1-high +1.5; SPP1-TAM &minus;0.8"],
               ["ATP &rarr; AMP", "CD39 / ENTPD1", "classical mono", "26%", "flat across states"]],
              [1.1*inch, 1.15*inch, 1.25*inch, 0.5*inch, 2.9*inch]))
st.append(P(
    "Source: <font face='Courier' size='8'>mhcCytotoxExhaustion/07_adenosine_signaling_sc</font> "
    "pool shares and <font face='Courier' size='8'>specificCellTypeAnalysis/01</font> "
    "state-vs-rest fits (Story3_adenosine_relay). The top source is bootstrap-stable in 100% of "
    "resamples for CD38, CD203a and CD73. Supporting gate analysis: a TREM2<super>+</super>"
    "SPP1<super>+</super> gate holds 59% of CD38 (+0.88 log2, p &lt; 0.001) and 71% of CD203a "
    "(+1.15, p &lt; 0.001) but is at parity for CD73 (+0.19, p 0.12); only 1.5% of those cells "
    "carry all three NAD<super>+</super>-route enzymes.", "note"))
st.append(callout(
    "The spatial prediction this creates",
    "If the cells that start the NAD<super>+</super> route are not the cells that finish it, then "
    "the CD38/CD203a hot zone and the CD73 hot zone should be <i>adjacent but offset</i>, not "
    "coincident. Four separate Gi* maps can test that; one composite score cannot. This is the "
    "reason for the design choice, and it is a falsifiable prediction, not a presentation "
    "preference."))
st.append(P(
    "<b>Why these four and not the receptors.</b> <i>Adora2a</i> and <i>Adora2b</i> are "
    "intracellular-signaling receptors rather than extracellular enzymes, and are detected in "
    "0.35% and 0.41% of cells. They are carried as maps for inspection but the downstream "
    "consequence of A2A/A2B signaling is scored instead, as "
    "GOBP_CELLULAR_RESPONSE_TO_CAMP (58 genes) with REACTOME_G_ALPHA_S_SIGNALLING_EVENTS as "
    "machinery control. cAMP is not adenosine-specific - PGE2, &beta;-adrenergic and histamine "
    "H2 converge on it - so GOBP_RESPONSE_TO_PROSTAGLANDIN_E (29 genes) is scored alongside as "
    "the competing input rather than ignored."))
st.append(P(
    "<b>CD203a is retained despite failing the single-gene detection gate</b> (0.81% of cells, "
    "range 0.15-2.12%). Its Gi* map is a <i>local rate of CD203a-positive cells</i>, not an "
    "expression hotspot, and is labeled as such. At k=10 the expected number of positive cells "
    "per neighborhood is 0.09 and the map is not interpretable; at k=50 it is 0.41. This is the "
    "reason the tail probabilities are computed by saddlepoint approximation rather than from a "
    "normal z (section 5.3).", "note"))

st.append(P("3.2 MHC-II - Cd74, H2-Aa, H2-Ab1, H2-Eb1, Ciita", "h2"))
st.append(P(
    "From <font face='Courier' size='8'>mhcCytotoxExhaustion</font>: PSCA, the antigen-specific "
    "CAR, drives an IFN-&gamma; &rarr; MHC &rarr; CXCL9/10 program in myeloid cells, with MHC-II "
    "core +2.3 to +3.4 SD and MHC-I machinery +1.9 to +3.2 SD. These five genes are the core of "
    "that result."))
st.append(callout(
    "A caveat that must travel with this panel",
    "The same analysis showed that <b>tumor-cell MHC-II signal is largely macrophage RNA</b>: the "
    "median intrinsic fraction is 0.04 for H2-Ab1, 0.22 for H2-Eb1, 0.25 for Cd74 and 0.30 for "
    "H2-Aa, against 0.53-0.81 for MHC-I. The earlier rtAdvantage/03 finding of CAR &times; RT "
    "MHC-II induction on tumor cells did not survive it. <b>No claim that RT or CAR induces "
    "MHC-II on tumor cells may be made from this object</b>, in single cell or spatially."))

st.append(P("3.3 Interferon - Gbp2, Irf1, Stat1, Isg15, Ifit1, Ifit3, Cxcl9, Cxcl10", "h2"))
st.append(P(
    "From <font face='Courier' size='8'>spp1Analysis/10</font> and "
    "<font face='Courier' size='8'>mhcCytotoxExhaustion</font>: PSCA versus TAG72 produces a "
    "reproducible interferon program in SPP1-TAMs and myeloid cells (Hallmark IFN-&gamma; NES "
    "+2.9 to +3.3), with <i>Gbp2</i>, <i>Irf1</i> and <i>Stat1</i> among the leading genes and "
    "<i>Cxcl9</i> at +3.9 log2 in classical monocytes, +3.1 in IFN-stimulated macrophages. "
    "Cell by cell, within every macrophage, monocyte and DC state, the IFN-&gamma; score tracks "
    "<i>Cxcl9</i>/<i>Cxcl10</i> in 96-100% of samples."))
st.append(P(
    "<i>Cxcl11</i>, the third CXCR3 ligand, is <b>absent from the reference annotation</b> and is "
    "excluded on data grounds rather than strain grounds.", "note"))

st.append(P("3.4 Cytotoxicity - Gzma, Gzmb, Prf1, Nkg7, Ccl5", "h2"))
st.append(P(
    "From <font face='Courier' size='8'>specificCellTypeAnalysis/03-04</font>. In abscopal tumors "
    "PSCA raises granzyme A-positive NK cells by +30.9 pp (p 0.010), CCL5-positive by +30.1 pp "
    "(p 0.005) and the cytotoxic NK subtype by +26.1 pp (p 0.005), all by exact relabelling with "
    "permutation-inverted intervals. At the expression level granzyme A is +2.57, granzyme B "
    "+1.83 and NKG7 +1.11 log2 CPM."))
st.append(callout(
    "This is the weakest panel in the spatial data, and should be read as such",
    "Detection per cell: Ccl5 14%, Gzmb 8.7%, Prf1 4.3%, Gzma 1.8%, Nkg7 1.8%. Four of the five "
    "genes cannot carry their own map. The module is run because Gi* pools over k neighbors and "
    "recovers a local rate, but it should be read at k=50 and not at k=10, and it is flagged "
    "sparse wherever reported. A sturdier parallel readout is run alongside it: CD8_T (45,824 "
    "cells) and NK (22,924) cell-type density in and around each zone, which does not depend on "
    "detecting a 1.8% transcript at all. Exclusion of cytotoxic cells and suppression of the "
    "cells that remain are different claims; both are tested."))
st.append(P(
    "GOBP_GRANZYME_MEDIATED_PROGRAMMED_CELL_DEATH_SIGNALING_PATHWAY is also scored, for "
    "continuity with the R01 submission which used it, but it contains <i>Fcgr4</i>, <i>Srgn</i>, "
    "<i>Lamp1</i> and <i>Bnip3</i> - myeloid and hypoxia genes - and a prior audit found it is "
    "not lymphoid-restricted. It is reported, not relied on.", "note"))

st.append(P("3.5 SPP1 / TREM2 - Spp1, Trem2, Apoe", "h2"))
st.append(P(
    "From <font face='Courier' size='8'>spp1Analysis</font> and "
    "<font face='Courier' size='8'>specificCellTypeAnalysis/01</font>. Among 48,475 macrophages, "
    "80% of TREM2-positive cells are Spp1-positive versus 57% of TREM2-negative cells (OR 2.9), "
    "and 40% of TREM2-positive cells are classified SPP1-TAM versus 8%. PSCA shrinks this "
    "population: Spp1-high macrophages &minus;13 pp at Tu1 (p 0.005) and &minus;17 pp at Tu2 "
    "(p 0.04), about two thirds of which is fewer cells of the high-expressing subclusters "
    "rather than lower expression within them."))

st.append(PageBreak())
st.append(P("4. How cells are scored", "h1"))
st.append(P(
    "All scoring uses <b>Tirosh et al., Science 2016</b>, as implemented by "
    "<font face='Courier' size='8'>scanpy.tl.score_genes</font>:"))
st.append(callout(
    "score = mean(panel genes) &minus; mean(control genes)",
    "The control genes are drawn from the <i>same expression bins</i> as the panel genes "
    "(ctrl_size 50, n_bins 25, random_state 0). This does two things at once: it stops a single "
    "high-expressing gene such as <i>Cd74</i> from dominating a five-gene panel, and it removes "
    "part of the depth effect for free, because control genes experience the same dropout as "
    "panel genes and cancel on subtraction."))
st.append(P(
    "The matrix is 2,088,557 cells &times; 19,059 genes with 1.77 billion stored values, which "
    "scanpy cannot hold in memory, so the identical algorithm is applied in a streaming pass over "
    "the zarr store. <b>That implementation was verified against "
    "<font face='Courier' size='8'>sc.tl.score_genes</font> itself</b> on a 120,000-cell "
    "subsample: maximum absolute difference 1.5e-06 and Pearson r = 1.000000 on all 15 sets "
    "(<font face='Courier' size='8'>qc/score_validation.csv</font>)."))
st.append(P(
    "The matrix scored is <font face='Courier' size='8'>X</font>, which is counts-per-10,000 "
    "followed by log1p - confirmed directly, expm1 row sums equal 10000.0 exactly. Raw counts are "
    "used only to compute total UMI. The four adenosine genes and the two receptors are not "
    "scored by this method at all; they are used as log CP10k values per cell, with no control-"
    "gene subtraction, because a single gene has no panel to average.", "note"))

st.append(P("5. Sequencing depth", "h1"))
st.append(P("5.1 Why normalization is not the end of it", "h2"))
st.append(P(
    "Counts-per-10,000 corrects the <i>size</i> of the counts. It cannot correct the fact that "
    "<b>a gene that was never sampled cannot be detected</b>. Consider two cells scored on the "
    "same five-gene panel:"))
st.append(tbl(["", "cell A", "cell B"],
              [["total UMI", "2,800", "250"],
               ["panel genes with any count", "5 of 5", "1 of 5"],
               ["four genes sitting at exactly zero", "no", "yes"],
               ["resulting module score", "high", "low"]],
              [3.0*inch, 1.6*inch, 1.6*inch], align_right=(1, 2)))
st.append(P(
    "Cell B may be just as high on this program biologically. It scores low because four of its "
    "five genes are at zero from dropout, not from biology. After CP10k the score therefore still "
    "correlates with total UMI. <b>That leftover dropout effect is what the regression targets.</b>"))

st.append(P("5.2 What the regression does", "h2"))
st.append(P(
    "Within each section, fit <font face='Courier' size='8'>score &asymp; a + b &times; "
    "log10(total UMI)</font> across all cells, and replace each cell's score with its residual "
    "from that line, plus the section mean so the units stay comparable. The value then answers a "
    "different question: not <i>how high is this cell</i> but <b>how high is this cell for a cell "
    "sequenced this deeply</b>."))
st.append(P(
    "The analogy is height and age. Compare two children's raw heights and you mostly learn their "
    "ages. Subtract the height expected for each child's age and what remains is how tall they "
    "are <i>for their age</i>. The residual is the same idea: how high the score is for that "
    "cell's depth.", "note"))
st.append(callout(
    "Why this matters specifically for a spatial hotspot analysis",
    "Sequencing depth is not scattered at random across a tissue section - it is spatially "
    "clustered, by density, by necrosis, by section edge. Patches are exactly what Getis-Ord Gi* "
    "is built to find. Without this correction Gi* can return a highly significant, visually "
    "convincing hot zone that is <b>a map of tissue morphology with a gene name attached to it</b>."))

st.append(P("5.3 Why the correction is nevertheless run as a test, not applied by default", "h2"))
st.append(P(
    "There is a reasonable case that it is unnecessary. CP10k already divides by total counts, "
    "and <font face='Courier' size='8'>score_genes</font> already subtracts expression-matched "
    "control genes, so the regression is potentially a <b>third</b> correction of the same "
    "problem - and over-correction can remove real signal, since a genuinely activated macrophage "
    "does have more RNA. It is also a straight-line fit of a relationship that may not be "
    "straight."))
st.append(P(
    "So the question is settled on the data rather than by argument. <b>Every field is run twice</b> "
    "- as scored, and depth-regressed - through an identical Gi* pipeline at k = 10, 25 and 50, "
    "and <b>log10 total UMI is itself run as a field</b>, so every result can be checked against "
    "the map of sequencing depth directly. Four things are compared: whether the hot zone moves "
    "(Jaccard, uncorrected vs regressed), whether either version overlaps the depth map, whether "
    "the cell-type composition of the zone changes, and whether any treatment conclusion changes. "
    "The outcome and a recommendation are in "
    "<font face='Courier' size='8'>_state/NOTE_depth_correction.md</font>; the decision on what "
    "the project standardizes on is the user's."))
st.append(P(
    "One consequence is worth stating separately. The four adenosine genes get no control-gene "
    "subtraction, since single genes do not go through <font face='Courier' size='8'>score_genes"
    "</font>. They receive CP10k only, so the depth-regression arm may matter more for them than "
    "for the pathway scores, and the bake-off reports them separately rather than pooled.", "note"))

st.append(P("5.4 A related correction, in the null rather than the field", "h2"))
st.append(P(
    "The standard Gi* z-score standardizes the local sum by its first two moments and reads the "
    "tail from a normal distribution. On a sparse, skewed field that is wrong: at k=25 it calls "
    "1.80% of cells hot for <i>Entpd1</i> where the true relabelling null gives 0.09%, a "
    "20-fold overstatement. Monte Carlo is not a usable substitute either - 200,000 draws cannot "
    "return a p below 5e-06, while Benjamini-Hochberg over ~65,000 cells needs p &lt; 8e-07 for "
    "even the top cell, so it reports 0.00% hot for <i>Cd38</i>, <i>Enpp1</i>, <i>Adora2a</i> and "
    "<i>Adora2b</i>, which is a property of the simulation and not of the tissue. The tail is "
    "therefore computed by <b>saddlepoint approximation</b> (Lugannani-Rice) on the exact "
    "empirical cumulant generating function of each section's values, which has no resolution "
    "floor and assumes no normality. It was checked against Monte Carlo over the range where "
    "Monte Carlo is valid "
    "(<font face='Courier' size='8'>hotspots/saddlepoint_vs_mc.csv</font>)."))

st.append(P("6. What this document does not establish", "h1"))
st.append(P(
    "&bull; <b>Adenosine is never measured.</b> Neither is protein. The entire relay is inferred "
    "from transcripts, in both single cell and spatial.<br/>"
    "&bull; <b>Spatial coincidence is not mechanism.</b> A cAMP-response hot zone overlapping a "
    "CD73 hot zone is consistent with adenosine signaling; it does not establish it, and the "
    "PGE2 arm is scored precisely because it is the leading alternative.<br/>"
    "&bull; <b>Cell-type annotation is cell2location output, unvalidated at protein level.</b> "
    "That is why no annotation is used to define any hot zone - zones are built from expression "
    "alone and annotation enters only afterwards, as a readout.<br/>"
    "&bull; <b>Sections, not cells, are the replicate.</b> With 2-4 sections per arm and site, "
    "exact relabelling floors at p = 0.005 for two pooled 3 v 3 strata and p = 0.10 for a single "
    "one. A per-cell test over 60,000 autocorrelated cells is not inference about treatment.<br/>"
    "&bull; <b>The custom panels are not an alternative to the published pathways.</b> Both are "
    "scored, by the same method, and reported together."))

doc = SimpleDocTemplate(str(OUT), pagesize=LETTER, leftMargin=0.85*inch, rightMargin=0.85*inch,
                        topMargin=0.8*inch, bottomMargin=0.85*inch,
                        title="Gene panel provenance - spatial validation",
                        author="rtAdvantage/spatialValidation")
doc.build(st, onFirstPage=footer, onLaterPages=footer)
print(f"wrote {OUT}")
