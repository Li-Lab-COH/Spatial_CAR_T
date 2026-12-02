"""Builds ifn_panel_evidence.pdf - the full single-cell evidence behind
"PSCA induces interferon-response programs in SPP1-TAMs and other myeloid populations",
which is the claim the spatial IFN-g panel rests on.

Audience: the lab, and a future reviewer. Every number traced to a results file.
"""
from pathlib import Path
from reportlab.lib.pagesizes import LETTER, landscape
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Table, TableStyle, PageBreak, Spacer)

OUT = Path(__file__).resolve().parent / "ifn_panel_evidence.pdf"
ACC, DARK, MUT = colors.HexColor("#b03a2e"), colors.HexColor("#1b2631"), colors.HexColor("#5d6d7e")
BAND, LIGHT = colors.HexColor("#f7f9fa"), colors.HexColor("#eef2f5")
GRN, AMB, RED = "#1a7f37", "#b8860b", "#a11b1b"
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
  cell=ParagraphStyle("c", parent=ss["Normal"], fontSize=7.9, leading=10.2, textColor=DARK),
  cellb=ParagraphStyle("cb", parent=ss["Normal"], fontSize=7.9, leading=10.2,
                       textColor=colors.white, fontName="Helvetica-Bold"))
P = lambda t, k="body": Paragraph(t, S[k])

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

def footer(c, d):
    c.saveState(); c.setFont("Helvetica",7.5); c.setFillColor(MUT)
    c.drawString(0.85*inch, 0.52*inch, "IFN panel - single-cell evidence base")
    c.drawRightString(7.65*inch, 0.52*inch, f"page {d.page}")
    c.setStrokeColor(colors.HexColor("#d5dbdf")); c.setLineWidth(0.4)
    c.line(0.85*inch, 0.68*inch, 7.65*inch, 0.68*inch); c.restoreState()

st = []
st.append(P("The interferon claim — single-cell evidence base", "title"))
st.append(P('Everything behind <i>"PSCA induces interferon-response programs in SPP1-TAMs and '
            'other myeloid populations"</i>, the result the spatial IFN panel rests on<br/>'
            "Sources: <font face='Courier' size='8'>results/mhc_cytotox/</font> "
            "(ledger_programs, de_panel_genes, de_panel_replication, gsea_family_replication, "
            "q1_ambient_estimate, spatial_handoff_programs) · 23 November 2026", "sub"))

st.append(P("Verdict in one box", "h1"))
st.append(box("The claim is well supported. Three things need attention before publication.",
  "<font color='#1a7f37'><b>Concrete:</b></font> PSCA raises interferon-response programs across "
  "the myeloid compartment — 11 effects at the project's top tier, every one reproducing in "
  "both strata, surviving leave-one-out, agreeing between two independent methods, and not "
  "explained by ambient RNA. Gene-level log2FC of +2 to +4 at padj down to 10⁻⁴⁵.<br/><br/>"
  "<font color='#b8860b'><b>Needs checking (1):</b></font> the response is <b>not IFN-γ-"
  "specific</b>. Hallmark IFN-α replicates just as strongly as IFN-γ, and the narrow "
  "REACTOME IFN-γ signalling set replicates <b>nowhere</b>.<br/>"
  "<font color='#b8860b'><b>Needs checking (2):</b></font> it is <b>not myeloid-exclusive</b>. "
  "Cancer and endothelial cells show the same genes moving, with high intrinsic (non-ambient) "
  "fractions.<br/>"
  "<font color='#a11b1b'><b>Needs fixing (3):</b></font> <b>the spatial panel is not the panel "
  "this analysis handed over.</b> See section 7.", AMB))

st.append(P("1. What was tested, and how", "h1"))
st.append(tbl(["element", "specification"],
  [["contrast", "<b>PSCA</b> = PSCA CAR vs TAG72 CAR at matched RT status and site. Run "
                "separately in the <b>no-RT</b> and <b>RT</b> strata, which is what "
                "\"replicated\" means throughout."],
   ["unit", "one mouse / sample. Never the cell."],
   ["gene level", "pseudobulk DESeq2 (pydeseq2 0.5.4) per cell type"],
   ["program level", "sample-level module scores, exact relabelling test"],
   ["pathway level", "GSEA prerank (weighted KS) on the Wald statistic, Hallmark + Reactome + GO BP"],
   ["tiering rule", "<b>Definitive</b> requires: both strata agree in sign, the FDR criterion is "
                    "met, a <b>second independent method</b> agrees, leave-one-mouse-out produces "
                    "<b>zero</b> sign flips, and the effect is not flagged ambient-suspect."]],
  [1.2*inch, 5.7*inch]))

st.append(P("2. Program level — the claims ledger", "h1"))
st.append(P("From <font face='Courier' size='8'>ledger_programs.csv</font>. Of 605 ledger rows, "
            "22 reach Definitive across all families; <b>11 of those are PSCA × IFN</b>, the "
            "single largest block in the ledger."))
st.append(tbl(["cell type", "ISG_core", "p", "IFNG_Hallmark", "p", "strata d₁ / d₂", "LOO flips", "rand pct"],
  [["<b>Intermediate_Mac</b>", "<b>+3.91</b>", "1.7e-5", "<b>+3.41</b>", "1.7e-5", "+3.71 / +4.11", "0", "1.00"],
   ["<b>Classical_Mono</b>", "+2.88", "1.7e-5", "+2.90", "1.7e-5", "+2.74 / +3.01", "0", "1.00"],
   ["<b>IFN_stimulated_Mac</b>", "+1.83", "3.3e-5", "+2.46", "6.7e-5", "+1.68 / +1.98", "0", "0.99"],
   ["<b>M2_like_Mac</b>", "+1.97", "2.0e-4", "+2.16", "6.7e-5", "+1.63 / +2.32", "0", "1.00"],
   ["<b>SPP1_TAM</b>", "+1.57", "2.0e-3", "+1.75", "7.2e-4", "+1.27 / +1.87", "0", "0.99"],
   ["cytotoxic_lymph", "+1.01", "0.032", "+0.45 <i>(Supported)</i>", "0.28", "+1.15 / +0.87", "0", "0.96"],
   ["cDC <i>(Supported)</i>", "+1.70", "4.0e-4", "+1.01", "0.033", "+1.20 / +2.19", "0", "1.00"],
   ["N1_like_Neu <i>(Supported)</i>", "+1.08", "0.017", "+0.88", "0.046", "+0.76 / +1.41", "0", "0.93"],
   ["<font color='#a11b1b'>Cancer_cell</font>", "+0.10", "0.81", "−0.65", "0.14",
    "−1.31 / +0.48", "0 / 4", "0.00"],
   ["<font color='#a11b1b'>NK</font>", "+0.19", "0.74", "+0.06", "0.92", "−0.65 / +1.02", "1", "0.34"],
   ["<font color='#a11b1b'>CD8_T</font>", "+0.73", "0.30", "+0.32", "0.65", "+0.08 / +1.37", "3", "0.75"]],
  [1.35*inch, 0.72*inch, 0.55*inch, 1.0*inch, 0.55*inch, 1.05*inch, 0.6*inch, 0.6*inch],
  right=(1,2,3,4,6,7), fs=7.4))
st.append(P("<b>rand pct</b> is the effect's percentile against random expression-matched programs "
            "of the same size — 1.00 means it exceeded every one of them. "
            "<b>LOO flips</b> is how many leave-one-mouse-out refits changed sign. The Definitive "
            "rows have zero.", "note"))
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
            "<b>YES</b> = significant with the same sign in <b>both</b> the no-RT and RT strata."))
st.append(tbl(["cell type", "Gbp2", "Irf1", "Stat1", "Isg15", "Ifit1", "Ifit3", "Cxcl9", "Cxcl10"],
  [["Intermediate_Mac", "<b>3.54</b>", "2.32", "1.65", "1.33", "0.76", "0.79", "3.38", "2.24"],
   ["Nonclassical_Mono", "3.43", "2.22", "1.20", ".", ".", ".", "<b>6.36</b>", "3.27"],
   ["Classical_Mono", "3.14", "2.24", "1.33", ".", "0.45", ".", "3.89", "1.02"],
   ["M2_like_Mac", "3.04", "2.27", "1.25", "0.92", ".", ".", "2.45", "1.61"],
   ["IFN_stimulated_Mac", "3.01", "2.19", "1.29", ".", ".", ".", "2.98", "0.83"],
   ["<b>SPP1_TAM</b>", "<b>2.69</b>", "<b>2.20</b>", "<b>1.04</b>", ".", ".", ".", "<b>2.40</b>", "<b>1.42</b>"],
   ["N1_like_Neu", "2.43", "2.23", "1.27", "0.89", ".", ".", "4.48", "."],
   ["N2_like_Neu", "2.44", "3.19", ".", ".", ".", ".", ".", "."],
   ["cDC", "1.21", "0.82", "0.77", "1.11", ".", ".", "3.01", "."],
   ["<font color='#b8860b'>Cancer_cell</font>", "<b>3.91</b>", "1.63", ".", ".", ".", ".", "2.65", "1.51"],
   ["<font color='#b8860b'>Endothelial</font>", "3.20", ".", "1.51", ".", ".", ".", "<b>4.06</b>", "3.67"],
   ["cytotoxic_lymph", "1.09", ".", "0.45", ".", ".", ".", ".", "."],
   ["<font color='#a11b1b'>CD8_T</font>", ".", ".", ".", ".", ".", ".", ".", "."],
   ["<font color='#a11b1b'>NK</font>", ".", ".", ".", ".", ".", ".", ".", "."]],
  [1.5*inch, 0.67*inch, 0.62*inch, 0.62*inch, 0.65*inch, 0.62*inch, 0.62*inch, 0.65*inch, 0.72*inch],
  right=tuple(range(1,9)), fs=7.4))
st.append(P("Values are the mean log2FC across the two strata where the gene replicated; "
            "\".\" = did not replicate. Strongest individual results: "
            "<i>Gbp2</i> in Classical_Mono +3.16, padj <b>5.5×10⁻⁴⁵</b>; "
            "<i>Gbp2</i> in Intermediate_Mac +3.55, padj 8.5×10⁻⁴³; "
            "<i>Cxcl9</i> in Classical_Mono +3.86, padj 1.0×10⁻²⁷.", "note"))
st.append(box("What this table actually says about the panel",
  "<b>Four genes carry the claim everywhere:</b> <i>Gbp2</i>, <i>Irf1</i>, <i>Stat1</i>, "
  "<i>Cxcl9</i> — replicated in 9–12 of 14 cell types.<br/>"
  "<b>Three are weak passengers:</b> <i>Isg15</i> replicates in 4, <i>Ifit1</i> in 2, "
  "<i>Ifit3</i> in 1. They are in the panel because they are canonical ISGs, not because this "
  "dataset shows them moving.<br/>"
  "<b>Neither NK nor CD8 shows a single replicated panel gene.</b> Whatever the spatial IFN zone "
  "is marking, the single-cell evidence says it is <b>not lymphocytes</b>.", GRN))

st.append(P("4. Pathway level — GSEA", "h1"))
st.append(P("From <font face='Courier' size='8'>gsea_family_replication.csv</font>, PSCA contrast, "
            "NES with replication across both strata:"))
st.append(tbl(["cell type", "HALLMARK IFN-γ", "repl.", "HALLMARK IFN-α", "repl.",
               "REACTOME IFN-γ signalling", "repl."],
  [["Intermediate_Mac", "+3.49", "YES", "+3.07", "YES", "+1.63", "<font color='#a11b1b'>no</font>"],
   ["M2_like_Mac", "+3.34", "YES", "+2.83", "YES", "+1.64", "<font color='#a11b1b'>no</font>"],
   ["Classical_Mono", "+3.31", "YES", "+2.78", "YES", "+1.42", "<font color='#a11b1b'>no</font>"],
   ["<b>SPP1_TAM</b>", "<b>+3.16</b>", "YES", "<b>+2.63</b>", "YES", "+1.65", "<font color='#a11b1b'>no</font>"],
   ["IFN_stimulated_Mac", "+3.03", "YES", "+2.54", "YES", "+1.19", "<font color='#a11b1b'>no</font>"],
   ["cytotoxic_lymph", "+2.08", "YES", "+1.33", "no", "+1.76", "no"],
   ["cDC", "+2.56", "no", "+2.34", "no", "+0.82", "no"],
   ["N1_like_Neu", "+2.24", "no", "+1.97", "no", "+0.65", "no"],
   ["NK", "+1.49", "no", "−0.99", "no", "+1.83", "no"],
   ["CD8_T", "+1.15", "no", "−1.73", "no", "+1.13", "no"],
   ["Cancer_cell", "−1.26", "no", "+0.86", "no", "−1.34", "no"]],
  [1.35*inch, 1.05*inch, 0.5*inch, 1.05*inch, 0.5*inch, 1.65*inch, 0.5*inch],
  right=(1,3,5), fs=7.4))

st.append(box("Checkpoint 1 — this is an interferon response, not an IFN-γ response",
  "Hallmark IFN-<b>α</b> replicates in exactly the same five cell types with NES +2.5 to "
  "+3.1, only slightly below IFN-γ. The two Hallmark sets share a large block of ISGs, so "
  "both being positive is expected and <b>does not discriminate type I from type II</b>.<br/><br/>"
  "The set that <i>would</i> discriminate — <b>REACTOME_INTERFERON_GAMMA_SIGNALING</b>, the "
  "narrow receptor/JAK/STAT set — reaches NES 1.19–1.65 and <b>replicates in no cell "
  "type at all</b>.<br/><br/>"
  "<b>Consequence for writing.</b> \"PSCA induces an interferon-response program\" is supported. "
  "\"PSCA induces an IFN-γ program\" is an over-reach from these data alone. If the IFN-γ "
  "attribution matters — and it does, because the mechanism is CAR-T-derived IFN-γ — it "
  "needs the <i>Ifng</i> ligand evidence (the NK work: CD4 T cells supply 39–56% of tumour "
  "<i>Ifng</i> transcripts in PSCA tumours vs 0–14% in TAG72), not the responder signature.", AMB))

st.append(PageBreak())
st.append(P("5. Controls that were run", "h1"))
st.append(tbl(["control", "result"],
  [["<b>Ambient RNA</b> (C1q/Ms4a7-based ρ decontamination)",
    "<font color='#1a7f37'>Passed.</font> No IFN row is ambient-suspect. Even in cancer cells the "
    "intrinsic fraction is <b>0.58–0.93</b> (Gbp2 0.84–0.93, Irf1 0.71–0.88, "
    "Stat1 0.72–0.85). Contrast with tumour MHC-II, where intrinsic fraction was 0.04–0.30 "
    "and the claim was withdrawn."],
   ["<b>Random expression-matched programs</b>",
    "<font color='#1a7f37'>Passed.</font> All Definitive rows sit at the 99–100th percentile "
    "of size- and expression-matched random gene sets."],
   ["<b>Leave-one-mouse-out</b>",
    "<font color='#1a7f37'>Passed.</font> Zero sign flips on every Definitive row."],
   ["<b>Two-strata replication</b>",
    "<font color='#1a7f37'>Passed.</font> Effect present separately with and without RT; "
    "d₁ and d₂ within ~20% of each other on the macrophage rows."],
   ["<b>Two independent methods</b>",
    "<font color='#1a7f37'>Passed</font> for all Definitive rows (GSEA and sample-level score "
    "contrasts agree in sign and significance)."],
   ["<b>Immediate-early / NF-κB confound</b>",
    "<font color='#b8860b'>Partly.</font> A tumour-wide IEG program tracks CAR×RT and was "
    "shown to entangle several myeloid results. Removing its 31 genes left the Hallmark result "
    "unchanged — but that check was done for the <b>CAR×RT</b> contrast, not explicitly "
    "for the PSCA main effect reported here."],
   ["<b>Multiple testing across the ledger</b>",
    "<font color='#a11b1b'>Not done as a global correction.</font> FDR is applied within panels "
    "and within GSEA runs, not across the 605 ledger rows. The IFN block would survive almost any "
    "correction (p ~10⁻⁵ with 605 tests), but this should be stated rather than assumed."]],
  [2.0*inch, 4.9*inch], fs=7.8))

st.append(P("6. The specificity question", "h1"))
st.append(box("Checkpoint 2 — \"myeloid\" is right as a centre of mass, wrong as a boundary",
  "<b>Genuinely absent:</b> NK and CD8_T. No replicated panel gene, no replicated GSEA set, "
  "program p 0.30–0.92. This is a real negative and it is useful — it means the spatial IFN "
  "zone is not a lymphocyte map.<br/><br/>"
  "<b>Genuinely present outside myeloid:</b> <i>Gbp2</i> replicates in <b>cancer cells</b> "
  "(+3.91, padj 5.6×10⁻⁵ / 1.1×10⁻⁹) and <b>endothelium</b> (+3.20), with "
  "<i>Cxcl9</i> at +2.65 and +4.06. Intrinsic fractions say this is not ambient. Interferon "
  "diffuses and acts on anything bearing the receptor, so this is biologically unsurprising — "
  "but it means the program is <b>not a myeloid marker</b>.<br/><br/>"
  "<b>An unexplained internal tension.</b> In cancer cells the individual genes replicate "
  "strongly while the <i>program score</i> gives \"No evidence\" with the two strata disagreeing "
  "in sign (d₁ −1.31, d₂ +0.48). Either the program score is diluted by its "
  "non-responsive members in that compartment, or something in the cancer pseudobulk is "
  "behaving differently. <b>Worth resolving before anyone asks.</b>", AMB))

st.append(P("7. The discrepancy that needs fixing", "h1"))
st.append(box("Checkpoint 3 — the spatial panel is not the panel this analysis handed over",
  "<font face='Courier' size='8'>spatial_handoff_programs.csv</font> recommends, for "
  "<b>ISG_core</b>, the genes:<br/>"
  "&nbsp;&nbsp;<b>Irf1, Irf7, Stat1, Isg15, Ifit1, Ifit3, Oasl1, Bst2, Gbp2, Gbp5</b><br/>"
  "with <i>transferable_frac = 1.000</i>, all 10 measurable in spatial and all 10 label-specific, "
  "and no gene higher in a competing label.<br/><br/>"
  "<b>The spatial pipeline used instead:</b> "
  "<i>Gbp2, Irf1, Stat1, Isg15, Ifit1, Ifit3, <b>Cxcl9, Cxcl10</b></i>.<br/><br/>"
  "So the spatial panel <b>drops</b> Irf7, Oasl1, Bst2, Gbp5 and <b>adds</b> Cxcl9 and Cxcl10, "
  "which belong to IFNG_Hallmark, not ISG_core. Cxcl9 and Cxcl10 are chemokines — outputs of "
  "the response rather than markers of it — and in spatial they are detected in only 10.7% "
  "and 11.0% of cells. The handoff list was chosen with documented transferability; the panel in "
  "use was not.<br/><br/>"
  "<b>Recommended:</b> re-run the spatial IFN field on the handoff ISG_core as the primary "
  "definition and keep the current 8-gene version as a sensitivity check. Nothing in the spatial "
  "conclusions obviously depends on this — the arm ordering reproduces with HALLMARK too — "
  "but the panel in the methods should be the one with a documented provenance.", RED))

st.append(P("8. What to assert, and how", "h1"))
st.append(tbl(["statement", "status"],
  [["PSCA raises interferon-response programs in SPP1-TAMs and across the mono/macrophage "
    "compartment, in both RT strata",
    "<font color='#1a7f37'><b>concrete</b></font>"],
   ["The effect is large: log2FC +2 to +4 on <i>Gbp2</i>/<i>Cxcl9</i>, GSEA NES +3.0 to +3.5",
    "<font color='#1a7f37'><b>concrete</b></font>"],
   ["It is absent in NK and CD8 T cells",
    "<font color='#1a7f37'><b>concrete</b></font>"],
   ["It is not explained by ambient RNA, by random gene sets, or by any single mouse",
    "<font color='#1a7f37'><b>concrete</b></font>"],
   ["RT does not induce it at the irradiated site, and reduces it at the abscopal site",
    "<font color='#1a7f37'><b>concrete</b></font>"],
   ["The program is <b>IFN-γ-specific</b>",
    "<font color='#b8860b'><b>not supported</b></font> — IFN-α is equally strong; use "
    "\"interferon-response\" and source the γ attribution from the <i>Ifng</i> ligand data"],
   ["The program is <b>myeloid-specific</b>",
    "<font color='#b8860b'><b>over-stated</b></font> — cancer and endothelial cells respond "
    "too, non-ambient"],
   ["The spatial panel is the validated single-cell panel",
    "<font color='#a11b1b'><b>false as built</b></font> — see section 7"]],
  [4.6*inch, 2.3*inch], fs=7.8))

st.append(P("9. Files to go to", "h1"))
st.append(P(
  "<font face='Courier' size='8'>results/mhc_cytotox/ledger_programs.csv</font> — tiered "
  "claims, one row per program × cell type × effect.<br/>"
  "<font face='Courier' size='8'>.../de_panel_genes.csv</font> and "
  "<font face='Courier' size='8'>de_panel_replication.csv</font> — gene level, with both "
  "strata and leave-one-out.<br/>"
  "<font face='Courier' size='8'>.../gsea_family_replication.csv</font> — NES and replication "
  "per pathway per cell type.<br/>"
  "<font face='Courier' size='8'>.../q1_ambient_estimate.csv</font> — per-sample intrinsic "
  "fraction for every panel gene.<br/>"
  "<font face='Courier' size='8'>.../spatial_handoff_programs.csv</font> — the recommended "
  "spatial gene lists and their transferability.<br/>"
  "<font face='Courier' size='8'>.../stands_out.csv</font>, "
  "<font face='Courier' size='8'>program_score_contrasts.csv</font> — the two-method "
  "agreement rule.<br/>"
  "Notebooks: <font face='Courier' size='8'>code/mhcCytotoxExhaustion/02, 03, 05, 06</font> and "
  "<font face='Courier' size='8'>code/spp1Analysis/10</font>."))

doc = SimpleDocTemplate(str(OUT), pagesize=LETTER, leftMargin=0.85*inch, rightMargin=0.85*inch,
                        topMargin=0.8*inch, bottomMargin=0.85*inch,
                        title="IFN panel - single-cell evidence base",
                        author="CAR-T spatial project")
doc.build(st, onFirstPage=footer, onLaterPages=footer)
print(f"wrote {OUT}")
