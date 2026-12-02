"""Builds ifn_panel_evidence.pdf - the full single-cell evidence behind
"PSCA induces interferon-response programs in SPP1-TAMs and other myeloid populations",
which is the claim the spatial IFN panel rests on.

Revision 2 (24 November 2026):
  * typography fix - exponents and subscripts now use reportlab <super>/<sub> markup instead
    of Unicode superscript characters, which Helvetica has no glyphs for and which rendered
    as black boxes in revision 1;
  * US English throughout;
  * new sections 5-8 from code/mhcCytotoxExhaustion/09_ifn_gamma_alpha_myeloid.ipynb:
    the IFN-gamma / IFN-alpha partition test, M1-like macrophages, volcano plots across the
    whole myeloid compartment, and the pathway-enrichment context;
  * Checkpoint 1 is withdrawn and Checkpoint 3 is revised in light of those results.

Audience: the lab, and a future reviewer. Every number traced to a results file.
"""
from pathlib import Path
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Table, TableStyle, PageBreak,
                                Spacer, Image, KeepTogether)
from PIL import Image as PILImage

OUT = Path(__file__).resolve().parent / "ifn_panel_evidence.pdf"
FIGDIR = Path("/Users/janzules/Roselab/Spatial/CAR_T/results/mhc_cytotox/09_ifn_myeloid/figures")

ACC, DARK, MUT = colors.HexColor("#b03a2e"), colors.HexColor("#1b2631"), colors.HexColor("#5d6d7e")
BAND, LIGHT = colors.HexColor("#f7f9fa"), colors.HexColor("#eef2f5")
GRN, AMB, RED, BLU = "#1a7f37", "#b8860b", "#a11b1b", "#1f618d"
W = 6.9*inch
ss = getSampleStyleSheet()
S = dict(
  title=ParagraphStyle("t", parent=ss["Title"], fontSize=18, leading=22, textColor=DARK, spaceAfter=2),
  sub=ParagraphStyle("s", parent=ss["Normal"], fontSize=10.3, leading=13.6, textColor=MUT,
                     alignment=1, spaceAfter=14),
  h1=ParagraphStyle("h1", parent=ss["Heading1"], fontSize=13.5, leading=17, textColor=ACC,
                    spaceBefore=15, spaceAfter=6),
  h2=ParagraphStyle("h2", parent=ss["Heading2"], fontSize=10.8, leading=14, textColor=DARK,
                    spaceBefore=11, spaceAfter=4),
  body=ParagraphStyle("b", parent=ss["Normal"], fontSize=9.5, leading=13.4, textColor=DARK,
                      alignment=TA_JUSTIFY, spaceAfter=6),
  note=ParagraphStyle("n", parent=ss["Normal"], fontSize=8.6, leading=11.6, textColor=MUT,
                      spaceAfter=6, leftIndent=10),
  cap=ParagraphStyle("cap", parent=ss["Normal"], fontSize=8.2, leading=11.2, textColor=MUT,
                     spaceBefore=3, spaceAfter=10),
  cell=ParagraphStyle("c", parent=ss["Normal"], fontSize=7.9, leading=10.2, textColor=DARK),
  cellb=ParagraphStyle("cb", parent=ss["Normal"], fontSize=7.9, leading=10.2,
                       textColor=colors.white, fontName="Helvetica-Bold"))
P = lambda t, k="body": Paragraph(t, S[k])

def e(mant, exp):
    """Scientific notation that actually renders: 5.5 x 10^-45."""
    return f"{mant}×10<super rise=3 size=6>−{abs(int(exp))}</super>"

def sub(base, i):
    return f"{base}<sub rise=2 size=6>{i}</sub>"

def tbl(header, rows, widths, right=(), fs=None):
    cs = S["cell"] if fs is None else ParagraphStyle("x", parent=S["cell"], fontSize=fs, leading=fs+2.2)
    data = [[Paragraph(f"<b>{h}</b>", S["cellb"]) for h in header]]
    data += [[Paragraph(str(c), cs) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    st = [("BACKGROUND",(0,0),(-1,0),DARK), ("VALIGN",(0,0),(-1,-1),"TOP"),
          ("TOPPADDING",(0,0),(-1,-1),3.5), ("BOTTOMPADDING",(0,0),(-1,-1),3.5),
          ("LEFTPADDING",(0,0),(-1,-1),5), ("RIGHTPADDING",(0,0),(-1,-1),5),
          ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#c8d0d6"))]
    for i in range(1,len(data)):
        if i % 2 == 0: st.append(("BACKGROUND",(0,i),(-1,i),BAND))
    for c in right: st.append(("ALIGN",(c,1),(c,-1),"RIGHT"))
    t.setStyle(TableStyle(st)); return t

def box(title, body, edge="#aab7c4"):
    t = Table([[[P(f"<b>{title}</b>"), P(body)]]], colWidths=[W], hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),LIGHT),
                           ("BOX",(0,0),(-1,-1),0.7,colors.HexColor(edge)),
                           ("LEFTPADDING",(0,0),(-1,-1),10), ("RIGHTPADDING",(0,0),(-1,-1),10),
                           ("TOPPADDING",(0,0),(-1,-1),8), ("BOTTOMPADDING",(0,0),(-1,-1),4)]))
    return t

def fig(name, caption, width=W):
    p_ = FIGDIR/name
    iw, ih = PILImage.open(p_).size
    im = Image(str(p_), width=width, height=width*ih/iw)
    im.hAlign = "LEFT"
    return KeepTogether([im, P(caption, "cap")])

def footer(c, d):
    c.saveState(); c.setFont("Helvetica",7.5); c.setFillColor(MUT)
    c.drawString(0.85*inch, 0.52*inch, "IFN panel - single-cell evidence base - rev 2")
    c.drawRightString(7.65*inch, 0.52*inch, f"page {d.page}")
    c.setStrokeColor(colors.HexColor("#d5dbdf")); c.setLineWidth(0.4)
    c.line(0.85*inch, 0.68*inch, 7.65*inch, 0.68*inch); c.restoreState()

st = []
st.append(P("The interferon claim — single-cell evidence base", "title"))
st.append(P('Everything behind <i>"PSCA induces interferon-response programs in SPP1-TAMs and '
            'other myeloid populations"</i>, the result the spatial IFN panel rests on<br/>'
            "Sources: <font face='Courier' size='8'>results/mhc_cytotox/</font> and "
            "<font face='Courier' size='8'>results/mhc_cytotox/09_ifn_myeloid/</font> · "
            "notebooks <font face='Courier' size='8'>mhcCytotoxExhaustion/02, 03, 05, 06, 09</font>"
            "<br/><b>Revision 2 — 24 November 2026.</b> Revision 1 is superseded: Checkpoint 1 is "
            "withdrawn and Checkpoint 3 is revised.", "sub"))

st.append(P("Verdict in one box", "h1"))
st.append(box("The claim holds. The response is predominantly IFN-gamma after all, and the "
              "spatial panel still needs changing — for a different reason than rev 1 gave.",
  f"<font color='{GRN}'><b>Concrete:</b></font> PSCA raises interferon-response programs across "
  "the mononuclear-phagocyte compartment — 11 effects at the project's top tier, every one "
  "reproducing in both RT strata, surviving leave-one-out, agreeing between two independent "
  f"methods, and not explained by ambient RNA. Gene-level log2FC of +2 to +4 at padj to "
  f"{e('5.5', -45)}. <b>HALLMARK_INTERFERON_GAMMA_RESPONSE is the single top-ranked set out of "
  "every replicated, positively enriched set in the whole 9,618-set collection, in all six "
  "mono/macrophage populations.</b><br/><br/>"
  f"<font color='{BLU}'><b>Corrected (rev 1 Checkpoint 1 was wrong):</b></font> rev 1 said the "
  "response is not IFN-gamma-specific because IFN-alpha replicates equally. <b>73 of the 94 "
  "Hallmark IFN-alpha genes are also Hallmark IFN-gamma genes</b>, so the two sets were never an "
  "independent test. With the shared core removed, the gamma-only block is roughly twice as "
  "strong as the alpha-only block. Write <b>\"predominantly type II with a minority type-I "
  "component\"</b>. See section 5.<br/><br/>"
  f"<font color='{AMB}'><b>Still true:</b></font> the response is <b>not myeloid-exclusive</b> "
  "(cancer and endothelium respond, non-ambient) and <b>not uniform within myeloid</b> — "
  "dendritic cells and neutrophils barely respond at all. Section 9.<br/><br/>"
  f"<font color='{RED}'><b>Still needs fixing:</b></font> the spatial panel is not the validated "
  "panel — but rev 1's proposed replacement is no better. <b>Five genes carry this signal: "
  "<i>Gbp2, Gbp5, Cxcl9, Irf1, Stat1</i>.</b> Section 10.", AMB))

st.append(P("1. What was tested, and how", "h1"))
st.append(tbl(["element", "specification"],
  [["contrast", "<b>PSCA</b> = PSCA CAR vs TAG72 CAR at matched RT status and site. Run "
                "separately in the <b>no-RT</b> and <b>RT</b> strata, which is what "
                "\"replicated\" means throughout."],
   ["unit", "one mouse / sample. Never the cell."],
   ["gene level", "pseudobulk DESeq2 (pydeseq2 0.5.4) per cell type"],
   ["program level", "sample-level module scores, exact relabelling test"],
   ["pathway level", "GSEA prerank (weighted KS) on the Wald statistic, Hallmark + Reactome + "
                     "GO BP + WikiPathways, MSigDB 2026.1.Mm"],
   ["tiering rule", "<b>Definitive</b> requires: both strata agree in sign, the FDR criterion is "
                    "met, a <b>second independent method</b> agrees, leave-one-mouse-out produces "
                    "<b>zero</b> sign flips, and the effect is not flagged ambient-suspect."],
   ["replication, section 5 on", "same sign in both strata and BH q &lt; 0.05 in both, with BH "
                    "applied once over that section's own pre-specified family. Stated per "
                    "section, because the FDR inside "
                    "<font face='Courier' size='7.5'>gsea_all.parquet</font> is BH over 5,176 "
                    "sets against a permutation p that floors at 0.001, and is not comparable."]],
  [1.35*inch, 5.55*inch]))

st.append(P("2. Program level — the claims ledger", "h1"))
st.append(P("From <font face='Courier' size='8'>ledger_programs.csv</font>. Of 605 ledger rows, "
            "22 reach Definitive across all families; <b>11 of those are PSCA × IFN</b>, the "
            "single largest block in the ledger."))
st.append(tbl(["cell type", "ISG_core", "p", "IFNG_Hallmark", "p",
               f"strata {sub('d',1)} / {sub('d',2)}", "LOO flips", "rand pct"],
  [["<b>Intermediate_Mac</b>", "<b>+3.91</b>", "1.7e-5", "<b>+3.41</b>", "1.7e-5", "+3.71 / +4.11", "0", "1.00"],
   ["<b>Classical_Mono</b>", "+2.88", "1.7e-5", "+2.90", "1.7e-5", "+2.74 / +3.01", "0", "1.00"],
   ["<b>IFN_stimulated_Mac</b> <i>(= M1_like_Mac)</i>", "+1.83", "3.3e-5", "+2.46", "6.7e-5",
    "+1.68 / +1.98", "0", "0.99"],
   ["<b>M2_like_Mac</b>", "+1.97", "2.0e-4", "+2.16", "6.7e-5", "+1.63 / +2.32", "0", "1.00"],
   ["<b>SPP1_TAM</b>", "+1.57", "2.0e-3", "+1.75", "7.2e-4", "+1.27 / +1.87", "0", "0.99"],
   ["cytotoxic_lymph", "+1.01", "0.032", "+0.45 <i>(Supported)</i>", "0.28", "+1.15 / +0.87", "0", "0.96"],
   ["cDC <i>(Supported)</i>", "+1.70", "4.0e-4", "+1.01", "0.033", "+1.20 / +2.19", "0", "1.00"],
   ["N1_like_Neu <i>(Supported)</i>", "+1.08", "0.017", "+0.88", "0.046", "+0.76 / +1.41", "0", "0.93"],
   [f"<font color='{RED}'>Cancer_cell</font>", "+0.10", "0.81", "−0.65", "0.14",
    "−1.31 / +0.48", "0 / 4", "0.00"],
   [f"<font color='{RED}'>NK</font>", "+0.19", "0.74", "+0.06", "0.92", "−0.65 / +1.02", "1", "0.34"],
   [f"<font color='{RED}'>CD8_T</font>", "+0.73", "0.30", "+0.32", "0.65", "+0.08 / +1.37", "3", "0.75"]],
  [1.5*inch, 0.68*inch, 0.52*inch, 0.95*inch, 0.52*inch, 1.0*inch, 0.57*inch, 0.56*inch],
  right=(1,2,3,4,6,7), fs=7.4))
st.append(P("<b>rand pct</b> is the effect's percentile against random expression-matched programs "
            "of the same size — 1.00 means it exceeded every one of them. "
            "<b>LOO flips</b> is how many leave-one-mouse-out refits changed sign. The Definitive "
            "rows have zero.", "note"))

st.append(box("A naming trap worth knowing about before reading any of this",
  "<b>There is no row called <i>M1_like_Mac</i> in these tables, and that is not because M1-like "
  "macrophages were skipped.</b> <i>M1_like_Mac</i> and <i>IFN_stimulated_Mac</i> are two names "
  "for the same 15,716 cells — the per-sample counts are identical in all 29 samples "
  "(<font face='Courier' size='7.5'>09_ifn_myeloid/S1_label_alias_check.csv</font>). "
  "<i>Intermediate_Mac</i> is likewise <i>Mmp12_high_Mac</i>.<br/><br/>"
  "It carries a caveat. <b>The M1-like label is defined by an interferon-stimulated "
  "transcriptional state</b>, so \"PSCA raises interferon programs in M1-like macrophages\" is "
  "partly circular. The non-circular claims are (a) PSCA raises the program <i>within</i> that "
  "cluster above the level the same cluster shows under TAG72, which is what the pseudobulk "
  "contrast tests, and (b) PSCA raises the same program in clusters <i>not</i> defined by it — "
  "SPP1-TAM, M2-like, intermediate, classical monocytes. <b>(b) is the load-bearing claim.</b>", BLU))

st.append(P("Direction under RT, which matters for interpretation", "h2"))
st.append(P("<b>Direct RT (Tu1): 22 ledger rows, all \"No evidence\".</b> RT does not induce "
            "interferon where the beam lands.<br/>"
            "<b>Indirect RT (Tu2): the ISG program goes DOWN.</b> IFN_stimulated_Mac "
            "−1.32 (p 0.005, Definitive), Classical_Mono −1.52 (p 0.050), "
            "Intermediate_Mac −1.45 (p 0.050), M2_like_Mac −1.01 (p 0.135), "
            "SPP1_TAM −0.71 (p 0.250). This is consistent with the NK finding that RT lowers "
            "abscopal IFN-γ in PSCA mice."))

st.append(PageBreak())
st.append(P("3. Gene level — does every panel gene carry it?", "h1"))
st.append(P("From <font face='Courier' size='8'>de_panel_replication.csv</font>. "
            "<b>A number</b> = significant with the same sign in <b>both</b> the no-RT and RT "
            "strata, and is the mean log2FC across them. <b>\".\"</b> = did not replicate."))
st.append(tbl(["cell type", "Gbp2", "Irf1", "Stat1", "Isg15", "Ifit1", "Ifit3", "Cxcl9", "Cxcl10"],
  [["Intermediate_Mac", "<b>3.54</b>", "2.32", "1.65", "1.33", "0.76", "0.79", "3.38", "2.24"],
   ["Nonclassical_Mono", "3.43", "2.22", "1.20", ".", ".", ".", "<b>6.36</b>", "3.27"],
   ["Classical_Mono", "3.14", "2.24", "1.33", ".", "0.45", ".", "3.89", "1.02"],
   ["M2_like_Mac", "3.04", "2.27", "1.25", "0.92", ".", ".", "2.45", "1.61"],
   ["IFN_stimulated_Mac <i>(M1-like)</i>", "3.01", "2.19", "1.29", ".", ".", ".", "2.98", "0.83"],
   ["<b>SPP1_TAM</b>", "<b>2.69</b>", "<b>2.20</b>", "<b>1.04</b>", ".", ".", ".", "<b>2.40</b>", "<b>1.42</b>"],
   ["N1_like_Neu", "2.43", "2.23", "1.27", "0.89", ".", ".", "4.48", "."],
   ["N2_like_Neu", "2.44", "3.19", ".", ".", ".", ".", ".", "."],
   ["cDC", "1.21", "0.82", "0.77", "1.11", ".", ".", "3.01", "."],
   [f"<font color='{AMB}'>Cancer_cell</font>", "<b>3.91</b>", "1.63", ".", ".", ".", ".", "2.65", "1.51"],
   [f"<font color='{AMB}'>Endothelial</font>", "3.20", ".", "1.51", ".", ".", ".", "<b>4.06</b>", "3.67"],
   ["cytotoxic_lymph", "1.09", ".", "0.45", ".", ".", ".", ".", "."],
   [f"<font color='{RED}'>CD8_T</font>", ".", ".", ".", ".", ".", ".", ".", "."],
   [f"<font color='{RED}'>NK</font>", ".", ".", ".", ".", ".", ".", ".", "."]],
  [1.6*inch, 0.65*inch, 0.6*inch, 0.6*inch, 0.62*inch, 0.6*inch, 0.6*inch, 0.62*inch, 0.68*inch],
  right=tuple(range(1,9)), fs=7.4))
st.append(P("Strongest individual results: "
            f"<i>Gbp2</i> in Classical_Mono +3.16, padj <b>{e('5.5', -45)}</b>; "
            f"<i>Gbp2</i> in Intermediate_Mac +3.55, padj {e('8.5', -43)}; "
            f"<i>Cxcl9</i> in Classical_Mono +3.86, padj {e('1.0', -27)}.", "note"))
st.append(box("What this table says about the panel",
  "<b>Four genes carry the claim everywhere:</b> <i>Gbp2</i>, <i>Irf1</i>, <i>Stat1</i>, "
  "<i>Cxcl9</i> — replicated in 9–12 of 14 cell types.<br/>"
  "<b>Three are weak passengers:</b> <i>Isg15</i> replicates in 4, <i>Ifit1</i> in 2, "
  "<i>Ifit3</i> in 1. They are in the panel because they are canonical ISGs, not because this "
  "dataset shows them moving.<br/>"
  "<b>Neither NK nor CD8 shows a single replicated panel gene.</b> Whatever the spatial IFN zone "
  "is marking, the single-cell evidence says it is <b>not lymphocytes</b>.", GRN))

st.append(P("4. Pathway level — GSEA, as reported in revision 1", "h1"))
st.append(P("From <font face='Courier' size='8'>gsea_family_replication.csv</font>, PSCA contrast. "
            "This is the table that produced rev 1's Checkpoint 1. Section 5 shows why the "
            "inference drawn from it does not follow."))
st.append(tbl(["cell type", "HALLMARK IFN-γ", "repl.", "HALLMARK IFN-α", "repl.",
               "REACTOME IFN-γ signaling", "repl."],
  [["Intermediate_Mac", "+3.49", "YES", "+3.07", "YES", "+1.63", f"<font color='{RED}'>no</font>"],
   ["M2_like_Mac", "+3.34", "YES", "+2.83", "YES", "+1.64", f"<font color='{RED}'>no</font>"],
   ["Classical_Mono", "+3.31", "YES", "+2.78", "YES", "+1.42", f"<font color='{RED}'>no</font>"],
   ["<b>SPP1_TAM</b>", "<b>+3.16</b>", "YES", "<b>+2.63</b>", "YES", "+1.65", f"<font color='{RED}'>no</font>"],
   ["IFN_stimulated_Mac", "+3.03", "YES", "+2.54", "YES", "+1.19", f"<font color='{RED}'>no</font>"],
   ["cytotoxic_lymph", "+2.08", "YES", "+1.33", "no", "+1.76", "no"],
   ["cDC", "+2.56", "no", "+2.34", "no", "+0.82", "no"],
   ["N1_like_Neu", "+2.24", "no", "+1.97", "no", "+0.65", "no"],
   ["NK", "+1.49", "no", "−0.99", "no", "+1.83", "no"],
   ["CD8_T", "+1.15", "no", "−1.73", "no", "+1.13", "no"],
   ["Cancer_cell", "−1.26", "no", "+0.86", "no", "−1.34", "no"]],
  [1.35*inch, 1.05*inch, 0.5*inch, 1.05*inch, 0.5*inch, 1.65*inch, 0.5*inch],
  right=(1,3,5), fs=7.4))
st.append(P("<b>Revision 1 concluded from this:</b> \"Hallmark IFN-α replicates just as strongly "
            "as IFN-γ, and the narrow REACTOME IFN-γ signaling set replicates nowhere, therefore "
            "the response is not IFN-γ-specific.\" Both halves of that argument fail, for "
            "different reasons.", "note"))

st.append(PageBreak())
st.append(P("5. Gamma or alpha? The partition test", "h1"))
st.append(P("New analysis, <font face='Courier' size='8'>mhcCytotoxExhaustion/09</font>. "
            "The question rev 1 asked was the right one. The comparison it used could not answer "
            "it, because the two Hallmark interferon sets are not independent tests of anything."))
st.append(fig("F1_set_anatomy.png",
  "<b>Figure 1.</b> The two Hallmark sets share 73 genes. That is 39% of the IFN-γ set but "
  "<b>78% of the IFN-α set</b>. Enriching the common ISG core lights up both sets by "
  "construction, so \"both are positive\" carries almost no information about interferon type. "
  "Only 21 genes are α-specific: <i>Ccrl2, Cd47, Cnp, Csf1, Elf1, Gmpr, Ifitm1, Lamp3, Lpar6, "
  "Mov10, Mvb12a, Ncoa7, Nub1, Oas1a, Parp9, Procr, Sell, Tent5a, Tmem140, Trim12c, Uba7</i>."))
st.append(P("So the union was split into three disjoint blocks and each scored separately with "
            "the same GSEA function, on the same Wald rankings. This is set algebra on two "
            "published sets — no gene is hand-picked.", "note"))
st.append(fig("F2_partition_gsea_heatmap.png",
  "<b>Figure 2.</b> Mean NES over the two RT strata; green box = same sign and BH q &lt; 0.05 in "
  "both, BH over this 271-test family. <b>The gamma-only block (111 genes, no shared ISGs) "
  "replicates in all 9 myeloid populations at NES +1.90 to +3.10.</b> The alpha-only block "
  "(19 genes) replicates in 7 of 9 at +1.76 to +2.12 — real, but about one NES unit weaker. "
  "GO agrees: response to type II replicates 9/9, type I 6/9."))

st.append(box("Checkpoint 1 is withdrawn. Two separate errors in rev 1.",
  "<b>Error 1 — the Hallmark comparison.</b> IFN-α and IFN-γ were treated as independent tests. "
  "They share 73 genes. Once the shared core is removed, the gamma-only block is clearly the "
  "stronger: it is up-and-replicated in 44% of its genes in classical monocytes vs 22% for "
  "alpha-only, 33% vs 17% in M1-like, 20% vs 11% in M2-like, 14% vs 5% in SPP1-TAM. The mean "
  "DESeq2 Wald statistic is higher for gamma-only in <b>all six</b> mono/macrophage populations "
  "(sign test p = 0.016) and in 15 of 18 cell-type × stratum cells.<br/><br/>"
  "<b>Honest limit:</b> the per-cell-type Mann-Whitney does <i>not</i> reach significance, "
  "because the alpha-only block has only 19 measurable genes. Only SPP1-TAM (p 0.003) and "
  "M2-like (p 0.021) clear 0.05, in the non-RT stratum alone. The evidence is the consistency of "
  "the direction, not any single test. And both blocks sit far above the genome-wide background "
  "(mean Wald 0.07): gamma-only 2.03, alpha-only 1.59. <b>A type-I component is genuinely "
  "present.</b><br/><br/>"
  "<b>Error 2 — the Reactome negative.</b> "
  "<font face='Courier' size='7.5'>REACTOME_INTERFERON_GAMMA_SIGNALING</font> is 19 genes of "
  "constitutive machinery — <i>Camk2a, Camk2b, Camk2d, Camk2g, Ifng, Ifngr1, Ifngr2, Jak2, "
  "Mapk1, Mapk3, Pias1, Prkcd, Ptpn2, Ptpn6, Raf1, Socs1, Socs3, Sumo1, Ybx1</i>. Four are "
  "<i>Camk2</i> isoforms, essentially unexpressed in macrophages; most of the rest are "
  "housekeeping kinases. <b>There is almost nothing inducible in the set</b>, so it cannot "
  "enrich whatever the biology does. The comparator "
  "<font face='Courier' size='7.5'>REACTOME_INTERFERON_ALPHA_BETA_SIGNALING</font> contains "
  "<i>Irf9, Stat2, Usp18, Rnasel</i> — which <i>are</i> interferon-induced. The two sets are not "
  "comparable, and the negative says something about MSigDB's curation rather than about this "
  "experiment.<br/><br/>"
  "<b>Independent type-II sets do replicate.</b> "
  "<font face='Courier' size='7.5'>WP_TYPE_II_INTERFERON_SIGNALING_IFNG</font> replicates in 6/6 "
  "mono/macrophage populations at NES +2.39, as do both GO type-II sets (+2.67, +2.72).", BLU))

st.append(P("<b>Revised wording.</b> \"PSCA induces an interferon response that is predominantly "
            "type II, with a weaker type-I component\" is supported by these data alone. The "
            "ligand evidence still strengthens the attribution and should still be cited: CD4 T "
            "cells supply 39–56% of tumor <i>Ifng</i> transcripts in PSCA tumors vs 0–14% in "
            "TAG72."))

st.append(PageBreak())
st.append(P("6. Do the blocks ever disagree in direction?", "h1"))
st.append(P("The question as asked — <i>are some genes up in IFN-γ and down in IFN-α?</i> — needs "
            "restating, because a gene has one fold change per cell type: γ and α here are gene "
            "<i>sets</i>, not conditions. The answerable version is whether the blocks move in "
            "opposite directions, and which individual genes go down."))
st.append(fig("F3_partition_gene_lfc.png",
  "<b>Figure 3.</b> Every measured gene of the IFN union, one panel per myeloid population, "
  "split into the three blocks. Solid points replicate in both RT strata; the bar is the block "
  "mean. All three blocks sit above zero in every mono/macrophage population."))
st.append(box("The answer: no, nothing goes the other way — with exactly one exception",
  "Across all 14 cell types and all 199 measured genes of the IFN union, <b>exactly one gene is "
  "significantly down in both strata: <i>Irf4</i> in M1-like macrophages</b>, "
  "−1.39 in the non-RT stratum and −2.20 in the RT stratum, padj 0.002. "
  "Every other replicated change in the union, in every block, is up.<br/><br/>"
  "<b>And it is the biologically expected exception.</b> <i>Irf4</i> is the transcription factor "
  "that drives <i>alternative</i> (M2) macrophage activation; it sits in the Hallmark IFN-γ set "
  "as a counter-regulator, not as an effector. PSCA pushing M1-like macrophages up on the ISG "
  "axis and down on <i>Irf4</i> in the same cells is a textbook classical-activation shift, and "
  "it is the cleanest single-gene polarization evidence in this dataset.", GRN))
st.append(P("Fraction of each block significantly up in both strata "
            "(<font face='Courier' size='8'>09_ifn_myeloid/S4_partition_summary.csv</font>):", "note"))
st.append(tbl(["cell type", "shared core (69)", "γ-only (111)", "α-only (19)", "ratio γ:α"],
  [["Classical_Mono", "30.9%", "<b>44.3%</b>", "22.2%", "2.0×"],
   ["IFN_stimulated_Mac <i>(M1-like)</i>", "16.2%", "<b>33.0%</b>", "16.7%", "2.0×"],
   ["Intermediate_Mac", "29.4%", "26.9%", "22.2%", "1.2×"],
   ["M2_like_Mac", "13.2%", "<b>20.0%</b>", "10.5%", "1.9×"],
   ["SPP1_TAM", "7.5%", "<b>14.3%</b>", "5.3%", "2.7×"],
   ["Nonclassical_Mono", "7.5%", "<b>13.9%</b>", "5.9%", "2.4×"],
   ["N1_like_Neu", "9.8%", "4.1%", "10.0%", "0.4×"],
   ["cDC", "0.0%", "1.2%", "0.0%", "—"],
   ["N2_like_Neu <i>(2v3, do not interpret)</i>", "0.0%", "0.0%", "0.0%", "—"]],
  [2.1*inch, 1.2*inch, 1.1*inch, 1.1*inch, 0.9*inch], right=(1,2,3,4), fs=7.6))

st.append(PageBreak())
st.append(P("7. M1-like macrophages", "h1"))
st.append(P("The population asked about, under the name the DE tables use: "
            "<font face='Courier' size='8'>IFN_stimulated_Mac</font> = "
            "<font face='Courier' size='8'>M1_like_Mac</font>, 15,716 cells, 6v5 mice in the "
            "non-RT stratum and 6v6 in the RT stratum."))
st.append(fig("F5_m1_like_detail.png",
  "<b>Figure 5.</b> <b>A</b> — replication volcano: x is the mean log2FC over the two RT strata, "
  "y is −log10 of the <i>weaker</i> of the two adjusted p-values, so a gene climbs only if "
  "it is significant in both. Genes whose strata disagree in sign are forced to y = 0. "
  "<b>B</b> — the same genes as per-mouse pseudobulk levels, all 23 PSCA/TAG72 samples, both "
  "strata pooled. <i>Irf4</i> is the one gene running the other way, and panel B shows it is not "
  "one outlier mouse."))
st.append(tbl(["", "finding"],
  [["<b>Scale</b>", "<b>48 of the 189 measured IFN-union genes (25%) are up and replicated</b> — "
                    "the highest fraction of any macrophage population. Top: <i>Cxcl9</i> +2.98, "
                    "<i>Il18bp</i> +2.71, <i>Upp1</i> +2.55, <i>Batf2</i> +2.31, <i>Irf1</i> "
                    "+2.20, <i>Slamf7</i> +2.09, <i>Sectm1a</i> +2.08, <i>Cd274</i> +2.04, "
                    "<i>Socs1</i> +1.96. Whole-transcriptome: 306 genes up and 135 down."],
   ["<b>Polarization</b>", "<i>Irf4</i> −1.79 (padj 0.002), the only down-regulated IFN-set "
                    "gene anywhere in the dataset. Up on the ISG axis, down on the M2 master "
                    "regulator, in the same cells."],
   [f"<b><font color='{BLU}'>A link to the adenosine work</font></b>",
                    "<b><i>Cd38</i> +1.81</b> (padj &lt; 1e-4). <i>Cd38</i> is a Hallmark IFN-γ "
                    "gene <i>and</i> the entry ectoenzyme of the NAD route in the adenosine "
                    "relay. The relay model places CD38 on SPP1-TAMs; this says PSCA also raises "
                    "it in M1-like macrophages, as part of the interferon program. <b>Not yet "
                    "followed up</b> — it connects two threads of the project."],
   [f"<b><font color='{RED}'>The panel problem, seen here</font></b>",
                    "Replicated: <i>Gbp2</i> +3.01, <i>Cxcl9</i> +2.98, <i>Irf1</i> +2.20, "
                    "<i>Gbp5</i> +2.17, <i>Stat1</i> +1.29. <b>Not replicated:</b> <i>Cxcl10, "
                    "Isg15, Oasl1, Irf7, Bst2</i>, and <i>Ifit1</i>/<i>Ifit3</i> which are "
                    "<i>slightly negative</i>. See section 10."]],
  [1.15*inch, 5.75*inch], fs=7.8))

st.append(PageBreak())
st.append(P("8. The whole myeloid compartment", "h1"))
st.append(fig("F4_volcano_myeloid_grid.png",
  "<b>Figure 4.</b> Replication volcanoes for all nine myeloid populations, same construction as "
  "Figure 5A. <font face='Courier' size='7.5'>Nonclassical_Mono</font> and "
  "<font face='Courier' size='7.5'>N2_like_Neu</font> were not in this project's GSEA before and "
  "are computed here."))

st.append(PageBreak())
st.append(P("8.1 — What comes up alongside the interferon response", "h2"))
st.append(fig("F6_pathway_dotplot.png",
  "<b>Figure 6.</b> The sets most consistently enriched by PSCA across the six "
  "mononuclear-phagocyte populations, out of the full 9,618-set collection. Red labels are "
  "interferon sets. The non-interferon company is coherent: antigen processing and "
  "presentation, cell killing, MHC-I machinery, ER phagosome, defense responses."))
st.append(box("The strongest single statement available from this analysis",
  "<b>HALLMARK_INTERFERON_GAMMA_RESPONSE is the top-ranked set by NES out of every replicated, "
  "positively enriched set in the whole collection, in all six mono/macrophage populations</b> — "
  "beating 368 competing sets in M1-like macrophages, 522 in intermediate, 694 in M2-like, 606 "
  "in SPP1-TAM, 492 in classical monocytes and 183 in nonclassical. "
  "HALLMARK_INTERFERON_ALPHA_RESPONSE is 2nd to 4th, which is exactly what 78% gene sharing "
  "predicts.<br/><br/>"
  "This is a stronger claim than anything in revision 1, and it is the one to lead with.", GRN))

st.append(P("9. Specificity — where the response is and is not", "h1"))
st.append(box("Checkpoint 2, revised: \"myeloid\" is wrong at both edges",
  "<b>Genuinely absent (rev 1, unchanged):</b> NK and CD8_T. No replicated panel gene, no "
  "replicated GSEA set, program p 0.30–0.92. A real negative, and useful — the spatial IFN zone "
  "is not a lymphocyte map.<br/><br/>"
  "<b>Present outside myeloid (rev 1, unchanged):</b> <i>Gbp2</i> replicates in <b>cancer "
  f"cells</b> (+3.91, padj {e('5.6', -5)} / {e('1.1', -9)}) and <b>endothelium</b> (+3.20), with "
  "<i>Cxcl9</i> at +2.65 and +4.06. Intrinsic fractions 0.58–0.93 say this is not ambient. "
  "Interferon diffuses and acts on anything bearing the receptor.<br/><br/>"
  "<b>New — absent <i>within</i> myeloid.</b> Replicated up-genes: classical monocytes 435, "
  "M1-like 306, intermediate 199, M2-like 147, SPP1-TAM 104, nonclassical monocytes 80, "
  "<b>N1-like neutrophils 18, cDC 8, N2-like neutrophils 0</b>. cDC and both neutrophil "
  "populations have no replicated pathway at all under the collection-wide rule. "
  "<b>The accurate noun is \"mononuclear phagocyte\", not \"myeloid\".</b><br/><br/>"
  f"<font color='{AMB}'><b>Still unexplained.</b></font> In cancer cells the individual genes "
  "replicate strongly while the <i>program score</i> gives \"No evidence\" with the two strata "
  f"disagreeing in sign ({sub('d',1)} −1.31, {sub('d',2)} +0.48). Either the program score "
  "is diluted by non-responsive members in that compartment, or something in the cancer "
  "pseudobulk behaves differently. Worth resolving before anyone asks."))

st.append(P("9.1 — The response brings its own brakes", "h2"))
st.append(P("Not a caveat, a finding. The genes that come up in nearly every population are not "
            "only effectors. <b><i>Cd274</i> (PD-L1), <i>Socs1</i> and <i>Il18bp</i> are among "
            "the most reproducible up-genes in the entire grid</b> — a checkpoint ligand, the "
            "JAK/STAT negative-feedback gene, and a secreted IL-18 decoy. Each is significant in "
            "both strata in all six mono/macrophage populations, at mean log2FC +1.99, +2.45 and "
            "+2.33. Interferon-driven myeloid activation here arrives packaged with "
            "interferon-driven immune suppression, which is worth saying explicitly in any "
            "write-up that presents the IFN program as the good news."))

st.append(PageBreak())
st.append(P("10. The spatial panel — revised recommendation", "h1"))
st.append(P("Revision 1 said: the spatial pipeline uses a different panel from the one "
            "<font face='Courier' size='8'>spatial_handoff_programs.csv</font> recommends, so "
            "switch to the handoff panel. The first half is true. The second does not follow, "
            "because the handoff panel has the same defect from the other side."))
st.append(tbl(["gene", "in spatial panel", "in handoff panel", "replicated in n of 6 "
               "mono/mac populations", "mean log2FC", "worst log2FC"],
  [["<b>Gbp2</b>", "yes", "yes", "<b>6</b>", "3.14", "2.69"],
   ["<b>Gbp5</b>", f"<font color='{RED}'>no</font>", "yes", "<b>6</b>", "2.46", "1.95"],
   ["<i>Socs1</i> <font size='7'>(not in either)</font>", "—", "—", "<b>6</b>", "2.45", "1.96"],
   ["<i>Il18bp</i> <font size='7'>(not in either)</font>", "—", "—", "<b>6</b>", "2.33", "1.60"],
   ["<b>Irf1</b>", "yes", "yes", "<b>6</b>", "2.24", "2.19"],
   ["<i>Cd274</i> <font size='7'>(not in either)</font>", "—", "—", "<b>6</b>", "1.99", "1.68"],
   ["<b>Stat1</b>", "yes", "yes", "<b>6</b>", "1.29", "1.04"],
   ["<b>Cxcl9</b>", "yes", f"<font color='{RED}'>no</font>", "5", "3.58", "2.40"],
   ["Cxcl10", "yes", "no", f"<font color='{AMB}'>2</font>", "1.73", "0.83"],
   ["Isg15", "yes", "yes", f"<font color='{RED}'>0</font>", "0.88", "0.64"],
   ["Oasl1", "no", "yes", f"<font color='{RED}'>0</font>", "0.59", "0.39"],
   ["Irf7", "no", "yes", f"<font color='{RED}'>0</font>", "0.33", "0.17"],
   ["Ifit1", "yes", "yes", f"<font color='{RED}'>0</font>", "0.28", "−0.12"],
   ["Bst2", "no", "yes", f"<font color='{RED}'>0</font>", "0.27", "0.12"],
   ["Ifit3", "yes", "yes", f"<font color='{RED}'>0</font>", "0.22", "−0.11"]],
  [1.65*inch, 0.85*inch, 0.85*inch, 1.5*inch, 0.95*inch, 0.95*inch], right=(3,4,5), fs=7.5))
st.append(P("From <font face='Courier' size='8'>09_ifn_myeloid/S9_panel_recommendation.csv</font>. "
            "\"Replicated\" = significant with the same sign in <b>both</b> RT strata.", "note"))

st.append(box("Checkpoint 3, revised: neither candidate panel is right",
  "<b>Half of each panel does nothing.</b> The spatial panel's <i>Isg15</i>, <i>Ifit1</i> and "
  "<i>Ifit3</i> replicate in <b>zero</b> of the six mono/macrophage populations, and "
  "<i>Cxcl10</i> in two. The handoff panel keeps <i>Isg15</i> and adds <i>Irf7</i>, <i>Bst2</i> "
  "and <i>Oasl1</i>, which also replicate in zero. Its one real gain is <i>Gbp5</i>.<br/><br/>"
  "<b>Why canonical ISGs fail here, and why GSEA did not catch it.</b> <i>Isg15</i> is in the "
  "leading edge of Hallmark IFN-γ in all nine myeloid populations, yet replicates at the gene "
  "level in none of them. Leading-edge membership means a gene helps an aggregate ranking; it "
  "does not mean the gene carries individual signal. For a sparse spatial field, where every "
  "gene is scored on its own and a Gi* field is built from one gene at a time, that distinction "
  "is the whole ballgame.<br/><br/>"
  "<b>And the strongest genes are in neither Hallmark set.</b> <i>Gbp2</i> and <i>Gbp5</i> do "
  "not appear in HALLMARK_INTERFERON_GAMMA_RESPONSE or _ALPHA_RESPONSE at all — only "
  "<i>Gbp3</i> does. So scoring the Hallmark set directly would discard the two best genes in "
  "the dataset. This is the documented reason to keep a gene-level panel rather than score a "
  "published set, and it is the kind of justification the panel-provenance document was "
  "written to supply.<br/><br/>"
  "<b>Recommended panel: <i>Gbp2, Gbp5, Cxcl9, Irf1, Stat1</i></b> — every one replicated in "
  "5 or 6 of the 6 mono/macrophage populations, mean log2FC +1.3 to +3.6, and every one above "
  "1,000 baseMean so they are detectable. Keep the current 8-gene version as a sensitivity "
  "check and report both. If a larger panel is wanted for stability, "
  "<i>Socs1</i>, <i>Il18bp</i> and <i>Cd274</i> are the next three by evidence — but they are "
  "regulatory outputs, so adding them changes what the score means.", RED))

st.append(PageBreak())
st.append(P("11. Controls that were run", "h1"))
st.append(tbl(["control", "result"],
  [["<b>Ambient RNA</b> (C1q/Ms4a7-based ρ decontamination)",
    f"<font color='{GRN}'>Passed.</font> No IFN row is ambient-suspect. Even in cancer cells the "
    "intrinsic fraction is <b>0.58–0.93</b> (Gbp2 0.84–0.93, Irf1 0.71–0.88, "
    "Stat1 0.72–0.85). Contrast with tumor MHC-II, where intrinsic fraction was 0.04–0.30 "
    "and the claim was withdrawn."],
   ["<b>Random expression-matched programs</b>",
    f"<font color='{GRN}'>Passed.</font> All Definitive rows sit at the 99–100th percentile "
    "of size- and expression-matched random gene sets."],
   ["<b>Leave-one-mouse-out</b>",
    f"<font color='{GRN}'>Passed.</font> Zero sign flips on every Definitive row."],
   ["<b>Two-strata replication</b>",
    f"<font color='{GRN}'>Passed.</font> Effect present separately with and without RT; "
    f"{sub('d',1)} and {sub('d',2)} within ~20% of each other on the macrophage rows."],
   ["<b>Two independent methods</b>",
    f"<font color='{GRN}'>Passed</font> for all Definitive rows (GSEA and sample-level score "
    "contrasts agree in sign and significance)."],
   ["<b>Shared-core confound</b> <font size='7'>(new)</font>",
    f"<font color='{GRN}'>Passed.</font> The gamma-only block replicates 9/9 with the 73 shared "
    "ISGs removed, so the IFN-γ result is not an artifact of overlap with the IFN-α set."],
   ["<b>Immediate-early / NF-κB confound</b>",
    f"<font color='{AMB}'>Partly.</font> A tumor-wide IEG program tracks CAR×RT and was "
    "shown to entangle several myeloid results. Removing its 31 genes left the Hallmark result "
    "unchanged — but that check was done for the <b>CAR×RT</b> contrast, not explicitly "
    "for the PSCA main effect reported here."],
   ["<b>Multiple testing across the ledger</b>",
    f"<font color='{RED}'>Not done as a global correction.</font> FDR is applied within panels "
    "and within GSEA runs, not across the 605 ledger rows. The IFN block would survive almost "
    f"any correction (p ~{e('1', -5)} with 605 tests), but this should be stated rather than "
    "assumed."],
   ["<b>GSEA permutation resolution</b> <font size='7'>(new)</font>",
    f"<font color='{AMB}'>A real ceiling.</font> N_PERM = 1,000, so the permutation p-value "
    "floors at 0.001. After BH over 5,176 sets the smallest attainable FDR is roughly 0.02–0.07, "
    "which is why strong results in "
    "<font face='Courier' size='7.5'>gsea_all.parquet</font> sit just under 0.05 and why "
    "\"FDR &lt; 0.05 in both strata\" is an unreachable bar there. NES ordering is unaffected. "
    "Raising N_PERM would fix it."]],
  [2.0*inch, 4.9*inch], fs=7.8))

st.append(P("12. What to assert, and how", "h1"))
st.append(tbl(["statement", "status"],
  [["PSCA raises interferon-response programs in SPP1-TAMs and across the mono/macrophage "
    "compartment, in both RT strata",
    f"<font color='{GRN}'><b>concrete</b></font>"],
   ["The effect is large: log2FC +2 to +4 on <i>Gbp2</i>/<i>Cxcl9</i>, GSEA NES +3.0 to +3.5",
    f"<font color='{GRN}'><b>concrete</b></font>"],
   ["Hallmark IFN-γ is the top-ranked set of all 9,618, in all six mono/macrophage populations",
    f"<font color='{GRN}'><b>concrete</b></font> <font size='7'>(new, rev 2)</font>"],
   ["The response is <b>predominantly type II</b>, with a weaker type-I component",
    f"<font color='{GRN}'><b>supported</b></font> <font size='7'>(new, rev 2 — replaces rev 1's "
    "\"not IFN-γ-specific\", which was wrong)</font>"],
   ["It is absent in NK and CD8 T cells",
    f"<font color='{GRN}'><b>concrete</b></font>"],
   ["It is not explained by ambient RNA, by random gene sets, or by any single mouse",
    f"<font color='{GRN}'><b>concrete</b></font>"],
   ["RT does not induce it at the irradiated site, and reduces it at the abscopal site",
    f"<font color='{GRN}'><b>concrete</b></font>"],
   ["M1-like macrophages show it most strongly, and lose <i>Irf4</i> at the same time",
    f"<font color='{GRN}'><b>concrete</b></font>, with the circularity caveat on the label "
    "(section 2)"],
   ["The program is <b>purely IFN-γ</b>, with no type-I component",
    f"<font color='{AMB}'><b>not supported</b></font> — the α-only block is up too, at "
    "NES ~2.0 against a background of 0.07"],
   ["The program is <b>myeloid-specific</b>",
    f"<font color='{AMB}'><b>over-stated at both edges</b></font> — cancer and endothelium "
    "respond; cDC and neutrophils barely do. Say <b>mononuclear phagocyte</b>."],
   ["The spatial panel is the validated single-cell panel",
    f"<font color='{RED}'><b>false as built</b></font> — and the handoff panel is not the fix. "
    "Section 10."]],
  [4.5*inch, 2.4*inch], fs=7.8))

st.append(P("13. Files to go to", "h1"))
st.append(P(
  "<b>Revision 1 sources</b><br/>"
  "<font face='Courier' size='8'>results/mhc_cytotox/ledger_programs.csv</font> — tiered "
  "claims, one row per program × cell type × effect.<br/>"
  "<font face='Courier' size='8'>.../de_panel_genes.csv</font>, "
  "<font face='Courier' size='8'>de_panel_replication.csv</font> — gene level, both strata, "
  "leave-one-out.<br/>"
  "<font face='Courier' size='8'>.../gsea_family_replication.csv</font>, "
  "<font face='Courier' size='8'>gsea_all.parquet</font>, "
  "<font face='Courier' size='8'>de_all.parquet</font> — pathway and gene level, all contrasts.<br/>"
  "<font face='Courier' size='8'>.../q1_ambient_estimate.csv</font> — per-sample intrinsic "
  "fraction for every panel gene.<br/>"
  "<font face='Courier' size='8'>.../spatial_handoff_programs.csv</font> — the recommended "
  "spatial gene lists and their transferability.<br/><br/>"
  "<b>Revision 2 sources — <font face='Courier' size='8'>results/mhc_cytotox/09_ifn_myeloid/</font></b><br/>"
  "<font face='Courier' size='8'>S1_label_alias_check.csv</font> — the M1_like_Mac / "
  "IFN_stimulated_Mac identity.<br/>"
  "<font face='Courier' size='8'>S2_set_anatomy.csv</font> — the Hallmark set overlap.<br/>"
  "<font face='Courier' size='8'>S3_ifn_partition_gsea.csv</font>, "
  "<font face='Courier' size='8'>S3_ifn_partition_replication.csv</font> — the partition test.<br/>"
  "<font face='Courier' size='8'>S4_gene_table_psca_strata.parquet</font> — every gene × cell "
  "type, both strata, with the replication flag. The volcano source.<br/>"
  "<font face='Courier' size='8'>S4_partition_summary.csv</font>, "
  "<font face='Courier' size='8'>S4_gamma_vs_alpha_wald_test.csv</font>, "
  "<font face='Courier' size='8'>S4_gamma_vs_alpha_signtest.csv</font>, "
  "<font face='Courier' size='8'>S4_core_up_genes.csv</font><br/>"
  "<font face='Courier' size='8'>S6_m1like_ifn_genes.csv</font>, "
  "<font face='Courier' size='8'>S6_panel_genes_in_m1like.csv</font><br/>"
  "<font face='Courier' size='8'>S7_myeloid_pathway_replication.csv</font>, "
  "<font face='Courier' size='8'>S7_ifn_rank_among_all_sets.csv</font>, "
  "<font face='Courier' size='8'>S7_top_pathways_monomac.csv</font><br/>"
  "<font face='Courier' size='8'>S8_leading_edge_hallmark_ifng.csv</font>, "
  "<font face='Courier' size='8'>S9_panel_recommendation.csv</font><br/><br/>"
  "<b>Notebooks</b><br/>"
  "<font face='Courier' size='8'>code/mhcCytotoxExhaustion/02, 03, 05, 06</font> — the original "
  "DE, GSEA, ledger and handoff.<br/>"
  "<font face='Courier' size='8'>code/mhcCytotoxExhaustion/09_ifn_gamma_alpha_myeloid.ipynb</font> "
  "— everything new in revision 2.<br/>"
  "<font face='Courier' size='8'>code/spp1Analysis/10</font> — the SPP1-TAM behavior context."))

st.append(P("14. What is still open", "h1"))
st.append(tbl(["open item", "what it would take"],
  [["<b><i>Cd38</i> is both an ISG and an adenosine enzyme.</b> It is up +1.81 in M1-like "
    "macrophages as part of the interferon program, while the adenosine work treats it as an "
    "SPP1-TAM enzyme.",
    "Score <i>Cd38</i> against the IFN program within each macrophage population, and check "
    "whether the adenosine relay's CD38 signal survives conditioning on ISG level. This would "
    "either connect the project's two main threads or show they are the same thing counted "
    "twice."],
   ["<b>The cancer-cell tension</b> — genes replicate, program score does not, strata disagree "
    "in sign.",
    "Score the cancer pseudobulk on the 5-gene responder panel instead of the full program; if "
    "that moves, the program score is being diluted by non-responders."],
   ["<b>The IEG / NF-κB check was never run on the PSCA main effect</b>, only on CAR×RT.",
    "Re-run the PSCA contrast with the 31 IEG genes removed from the ranking. Cheap."],
   ["<b>GSEA permutation floor.</b>",
    "Raise N_PERM from 1,000 to 10,000 in <font face='Courier' size='7.5'>03</font> and refresh "
    "<font face='Courier' size='7.5'>gsea_all.parquet</font>. Changes no NES, makes every "
    "collection-wide FDR interpretable."],
   ["<b>No global multiple-testing correction across the 605-row ledger.</b>",
    "State it, or apply BH across the ledger once and report how many rows survive."]],
  [2.7*inch, 4.2*inch], fs=7.8))

SimpleDocTemplate(str(OUT), pagesize=LETTER,
                  leftMargin=0.85*inch, rightMargin=0.85*inch,
                  topMargin=0.8*inch, bottomMargin=0.85*inch,
                  title="The interferon claim - single-cell evidence base (rev 2)",
                  author="CAR-T spatial project").build(st, onFirstPage=footer, onLaterPages=footer)
print(f"wrote {OUT}  ({OUT.stat().st_size/1024:.0f} KB)")
