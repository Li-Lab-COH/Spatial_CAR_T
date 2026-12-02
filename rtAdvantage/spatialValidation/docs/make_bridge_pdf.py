"""Builds bridge_singlecell_spatial.pdf.

The two halves of this project are documented separately - ifn_panel_evidence.pdf for the
single-cell side, catchup_2026-11-24.pdf for the spatial side - and nothing joins them. This
document is the join: claim by claim, what single cell established, what spatial did with it,
and what may be said out loud. It also carries the three decisions still sitting with Jonathan.

Standing document, not a snapshot - update in place rather than date-stamping.
"""
from pathlib import Path
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Table, TableStyle, PageBreak,
                                Spacer, Image as RLImage, KeepTogether)
from PIL import Image as PILImage

HERE = Path(__file__).resolve().parent
OUT = HERE/"bridge_singlecell_spatial.pdf"
FIGS = [Path("/Users/janzules/Roselab/Spatial/CAR_T/results/rt_advantage/spatial_validation/colocalization/figures"),
        Path("/Users/janzules/Roselab/Spatial/CAR_T/results/mhc_cytotox/09_ifn_myeloid/figures")]

ACC, DARK, MUT = colors.HexColor("#1f618d"), colors.HexColor("#1b2631"), colors.HexColor("#5d6d7e")
GOOD, WARN, BAD, ACCH = "#1a7f37", "#b8860b", "#a11b1b", "#1f618d"
BAND, LIGHT = colors.HexColor("#f7f9fa"), colors.HexColor("#eef2f5")
W = 6.9*inch
ss = getSampleStyleSheet()
S = dict(
  title=ParagraphStyle("t", parent=ss["Title"], fontSize=18, leading=22, textColor=DARK, spaceAfter=2),
  sub=ParagraphStyle("s", parent=ss["Normal"], fontSize=10.2, leading=13.4, textColor=MUT,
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
  cell=ParagraphStyle("c", parent=ss["Normal"], fontSize=8.0, leading=10.4, textColor=DARK),
  cellb=ParagraphStyle("cb", parent=ss["Normal"], fontSize=8.0, leading=10.4,
                       textColor=colors.white, fontName="Helvetica-Bold"))
P = lambda t, k="body": Paragraph(t, S[k])
C = lambda t: f"<font face='Courier' size='8'>{t}</font>"

def tbl(header, rows, widths, right=(), fs=None):
    cs = S["cell"] if fs is None else ParagraphStyle("x", parent=S["cell"], fontSize=fs, leading=fs+2.3)
    data = [[Paragraph(f"<b>{h}</b>", S["cellb"]) for h in header]]
    data += [[Paragraph(str(c), cs) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    st = [("BACKGROUND",(0,0),(-1,0),DARK), ("VALIGN",(0,0),(-1,-1),"TOP"),
          ("TOPPADDING",(0,0),(-1,-1),4), ("BOTTOMPADDING",(0,0),(-1,-1),4),
          ("LEFTPADDING",(0,0),(-1,-1),6), ("RIGHTPADDING",(0,0),(-1,-1),6),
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
    p = next((d/name for d in FIGS if (d/name).exists()), None)
    if p is None: return [P(f"[missing figure: {name}]", "note")]
    w, h = PILImage.open(p).size
    ww, hh = width, width*h/w
    if hh > 8.0*inch: ww, hh = 8.0*inch*w/h, 8.0*inch
    im = RLImage(str(p), width=ww, height=hh); im.hAlign = "LEFT"
    return [im, P(f"<b>{name}</b> &nbsp; {caption}", "cap")]

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(MUT)
    c.drawString(0.85*inch, 0.52*inch, "Single cell <-> spatial bridge - standing document")
    c.drawRightString(7.65*inch, 0.52*inch, f"page {d.page}")
    c.setStrokeColor(colors.HexColor("#d5dbdf")); c.setLineWidth(0.4)
    c.line(0.85*inch, 0.68*inch, 7.65*inch, 0.68*inch); c.restoreState()

st = []
st.append(P("Single cell and spatial — the joined-up picture", "title"))
st.append(P("What single cell established, what spatial did with it, and what may be said out "
            "loud<br/>CAR-T / Myc-CaP prostate · PSCA vs TAG72 CAR ± RT · single cell + Visium "
            "HD, 32 sections, 2,088,557 segmented cells<br/>"
            "<b>Standing document — updated in place.</b> Last revised 1 December 2026.", "sub"))

st.append(P("Why this document exists", "h1"))
st.append(P(
  "The two halves of the project are documented well and separately. "
  f"{C('ifn_panel_evidence.pdf')} carries the single-cell evidence; "
  f"{C('catchup_2026-11-24.pdf')} carries the spatial pipeline. Nothing joins them, so the "
  "relationship between a single-cell claim and its spatial fate has to be held in your head. "
  "That is where mistakes get made — it is how an unsupported RT+PSCA number ended up bolded in "
  "a briefing, and how a withdrawn interferon claim stayed in circulation for a day.<br/><br/>"
  "This document is the join, claim by claim. It does not repeat the evidence; it records the "
  "verdict and points at the document that holds the working."))
st.append(box("The division of labor, which is the premise of everything below",
  "<b>Single cell is where mechanistic statements are made. Spatial validates and supplies "
  "tissue context.</b> Spatial does not discover these programs — it asks whether programs "
  "already established in single cell have spatial structure, and where. Every custom panel was "
  "derived on the single-cell object and tested on the spatial object: a different assay, "
  "different cells, different library preparation. That is the ordinary structure of a "
  "validation experiment and it is what keeps the panels from being circular.<br/><br/>"
  "The practical consequence is that <b>a spatial negative does not overturn a single-cell "
  "positive.</b> It bounds what can be said about tissue organization. Several rows below are "
  "exactly that case.", ACCH))

st.append(P("1. Where things stood at the end of 24 November", "h1"))
st.append(P("The last working session. Nothing has been touched since; this is the state you are "
            "returning to.", "note"))
st.append(P("Spatial — new stages 12 and 12b", "h2"))
st.append(tbl(["", "what happened"],
  [["<b>FDR dropped from Gi*</b>",
    "Your call, implemented. Gi* measures local elevation; it is not a test of a biological "
    "hypothesis, so a per-cell significance call corrected across ~65,000 autocorrelated cells "
    "was the wrong frame. <b>66 flag columns stripped from the parquets</b> "
    f"({C('12b_strip_fdr_columns.py')}; originals in {C('hotspots/_superseded_fdr/')}). Stage 03 "
    "patched so re-runs do not emit them."],
   ["<b>New primary statistic</b>",
    "<b>Whole-field correlation replaced zone-Jaccard</b> as the primary co-localization test — "
    "every cell in the section, no threshold, no cut. The 5% zone is kept only for composition, "
    "distance and figures, where a set of cells is genuinely needed."],
   ["<b>The headline changed</b>",
    "The best-supported claim is now <b>PSCA couples MHC-II + cytotoxic + IFN-γ territory</b> "
    "(Tu2, p 0.002 / 0.011, clean depth controls) — <b>not</b> the CD73-cold story."],
   ["<b>New clean result</b>",
    "<b>PSCA separates CD73 and CD38 territory at Tu1</b> (p 0.009, both depth controls null)."],
   ["<b>Demotion</b>",
    "<b>The CD73 dissociation is now a Tu2-only claim.</b> At Tu1 the continuous test is null "
    "(p 0.852) while the depth control is significant (p 0.009)."],
   ["<b>Your Tu1 CD73 question</b>",
    "Tested directly. <b>Direction reproduces; CAR-specificity undecidable.</b> Section 3."],
   ["<b>Two data bugs fixed</b>",
    f"The {C('RTCyPSCA_1_2')} / {C('RTCyPSCA_1_5')} same-animal error (RT+PSCA Tu1 is n = 3, not "
    "4) and the zero-cell pseudocount in the composition table (absent cell type scored +4.25 "
    "log2 OR, reading as maximal enrichment)."]],
  [1.45*inch, 5.45*inch], fs=7.9))

st.append(P("Single cell — new notebook " + C("mhcCytotoxExhaustion/09"), "h2"))
st.append(tbl(["", "what happened"],
  [["<b>IFN-γ vs IFN-α</b>",
    "My earlier \"not IFN-γ-specific\" claim is <b>withdrawn</b>. The two Hallmark sets share 73 "
    "genes — 78% of the α set sits inside the γ set — so they were never an independent test. "
    "Partitioned, the response is <b>predominantly type II</b>."],
   ["<b>A naming trap</b>",
    f"{C('M1_like_Mac')} = {C('IFN_stimulated_Mac')}, the same 15,716 cells. The M1 results were "
    "in the ledger all along under the other name."],
   ["<b>Polarization</b>",
    "<b><i>Irf4</i> −1.79 in M1-like macrophages</b> — the only down-regulated IFN-set gene "
    "anywhere in the dataset. M2 master regulator down while ISGs go up."],
   ["<b>Panel recommendation</b>",
    "<b><i>Gbp2, Gbp5, Cxcl9, Irf1, Stat1</i></b> for the spatial IFN field. This is decision 2 "
    "in section 5."]],
  [1.45*inch, 5.45*inch], fs=7.9))

st.append(PageBreak())
st.append(P("2. The claims, joined", "h1"))
st.append(P("One row per claim. <b>Single cell</b> is where it was established; <b>spatial</b> is "
            "what happened when it was taken to tissue; <b>say this</b> is the form that survives "
            "both."))
st.append(tbl(["claim", "single cell", "spatial", "say this"],
  [["<b>PSCA induces an interferon-response program in mononuclear phagocytes</b>",
    f"<font color='{GOOD}'>Definitive.</font> 11 ledger rows; Hallmark IFN-γ is the "
    "<b>top-ranked set of all 9,618</b> in all six mono/mac populations",
    f"<font color='{GOOD}'>Supported.</font> PSCA couples the MHC-II, cytotoxic and IFN-γ fields "
    "into one territory (Tu2, p 0.002 / 0.011, controls clean)",
    "<b>The strongest joint claim in the project.</b> Single cell says what; spatial says it is "
    "one territory, not three"],
   ["The response is predominantly <b>type II</b>",
    f"<font color='{GOOD}'>Supported.</font> γ-only block replicates 9/9 at NES +1.9 to +3.1; "
    "α-only 7/9 and ~1 NES weaker; WP type-II replicates 6/6",
    "not addressable",
    "\"Predominantly type II with a minority type-I component.\" Source the γ attribution from "
    "the <i>Ifng</i> ligand data, not the responder signature"],
   ["It is <b>myeloid</b>",
    f"<font color='{WARN}'>Over-stated.</font> cDC 8 replicated up-genes, N1 neu 18, N2 neu 0 — "
    "against 435 in classical monocytes",
    f"<font color='{WARN}'>Same picture.</font> cDC and both neutrophil sets have no replicated "
    "pathway at all",
    "<b>Say \"mononuclear phagocyte\", not \"myeloid\".</b> Both halves agree on this"],
   ["It is <b>absent in NK and CD8 T</b>",
    f"<font color='{GOOD}'>Concrete.</font> Zero replicated panel genes, program p 0.30–0.92",
    "—",
    "A real and useful negative: the spatial IFN zone is not a lymphocyte map"],
   ["<b>Adenosine relay</b>: SPP1-TAM CD38/CD203a → other-TAM CD73, two cells",
    f"<font color='{GOOD}'>Established</font> in single cell",
    f"<font color='{BAD}'>Adjacency killed</font> (stage 07b: all four pairs <i>less</i> "
    f"relay-shaped than their depth control). <font color='{GOOD}'>But territory separation "
    "rescued:</font> PSCA separates CD73 and CD38 territory at Tu1, p 0.009, controls clean",
    "\"The enzymes occupy different territory\" — <b>yes</b>. \"The enzymes sit in adjacent "
    "cells\" — <b>no, never put this on a figure</b>"],
   ["<b>CD73-cold tissue holds the MHC-II and cytotoxic programs</b>",
    "—",
    f"<font color='{WARN}'>Weakened.</font> Tu2 only; and depth × CD73 differs by arm at Tu2 "
    "(p 0.019), so even there it is not clean",
    "Quote Tu2, carry the CD73 depth caveat, and treat Tu1 as unresolved"],
   ["<b>RT lowers myeloid CD73 at the irradiated tumor</b>",
    f"<font color='{GOOD}'>CAR × RT interaction</font>, p 0.005–0.040 across four myeloid "
    "populations",
    f"<font color='{WARN}'>Direction reproduces; CAR-specificity undecidable.</font> Section 3",
    "\"Supportive of, not independent validation of.\" Quote the direction and the PSCA-"
    "background numbers"],
   ["<b>RT leaves no reproducible signature of its own</b>",
    f"<font color='{GOOD}'>Concrete.</font> No compartment",
    f"<font color='{GOOD}'>Concrete.</font> RT effects in the PSCA and TAG72 backgrounds agree "
    "at chance — 49% and 55% sign agreement, r −0.09 and +0.09",
    "<b>Both halves agree, independently.</b> This is evidence of absence, not absence of "
    "evidence"]],
  [1.35*inch, 1.75*inch, 1.9*inch, 1.9*inch], fs=7.3))

st.append(PageBreak())
st.append(P("3. The one claim that crosses both halves and only half-lands", "h1"))
st.append(P(
  "The single-cell finding: <b>RT lowers CD73 in myeloid cells at the irradiated tumor</b>, as "
  "a CAR × RT interaction (M1-like p 0.040, intermediate 0.010, classical monocyte 0.005, "
  "patrolling monocyte 0.020). This is the result you most wanted spatial to carry, so it gets "
  "its own section."))
st += fig("F3_tu1_cd73.png",
          "Spatial test at Tu1. Readout: CD73 in myeloid cells relative to the rest of the same "
          "section, depth-regressed within section — a section-level mean cannot be used here "
          "because between-section magnitude is dominated by a nuisance axis. One point per "
          "mouse.")
st.append(tbl(["contrast", "estimate", "p"],
  [["RT in the PSCA background", "−0.13", "0.114"],
   ["RT in the TAG72 background", "−0.18", "0.100 <i>(the floor at 3v2)</i>"],
   ["RT pooled over both backgrounds", "−0.16", "<b>0.0086</b>"],
   ["RT pooled, depth-adjusted", "−0.11", "0.014"],
   ["<b>CAR × RT</b>", "<b>+0.05</b>", "<b>0.64 / 0.71</b>"]],
  [3.2*inch, 1.3*inch, 2.4*inch], right=(1,)))
st.append(box("What this is worth",
  f"<font color='{GOOD}'><b>Direction reproduces.</b></font> In the PSCA background every way "
  "of measuring it points down — relative score −0.13, top-quartile count −4.1 pp, detection "
  "ratio −0.09. Leave-one-mouse-out: 13/13 hold, 0 flip sign. Of seven myeloid readouts only "
  "CD73 moves; CD39, CD38, CD203a, MHC-II, Cd74, IFN-γ and the depth control are flat.<br/><br/>"
  f"<font color='{BAD}'><b>But do not quote the pooled p = 0.0086 as confirmation.</b></font> "
  "Half of it comes from the TAG72 stratum, whose no-RT baseline is two sections with median "
  "UMI 316 and 581 — the two shallowest at Tu1 — and 10.4% <i>Nt5e</i> detection against ~36% "
  "in every other arm. Weaken the readout to a plain count and that contrast <b>reverses</b> "
  "(+12.7 pp) while PSCA stays negative (−4.1 pp).<br/><br/>"
  "<b>So CAR-specificity cannot be decided spatially</b>, in either direction. The honest "
  "sentence: <i>the spatial data are consistent with the single-cell CD73 finding in the PSCA "
  "background and silent on whether it is CAR-specific.</i>", WARN))
st.append(P(
  f"<b>Generalises beyond this result:</b> {C('CyT72')} at Tu1 is two shallow sections. Any Tu1 "
  "claim that leans on the TAG72 baseline inherits that problem.", "note"))

st.append(PageBreak())
st.append(P("4. What spatial took away", "h1"))
st.append(P("Kept here so it stays taken away. Each of these was believed at some point."))
st.append(tbl(["retired", "why", "replaced by"],
  [["\"The adenosine enzymes sit in adjacent, non-overlapping cells\"",
    "Stage 07b. With depth held fixed, all four ectoenzyme pairs are <i>less</i> relay-shaped "
    "than their own detection-matched control (every p 0.0001). The unstratified version looked "
    "convincing because <i>gene &gt; 0</i> is a detection call and depth is spatially patchy",
    "\"CD73 and CD38 occupy different territory\" — now positively supported at Tu1 (p 0.009)"],
   ["\"RT+PSCA drives MHC-II into CD73-cold tissue (4.6× chance)\"",
    "Never tested — only the pooled PSCA main effect was. And RT+PSCA Tu1 is 3 animals, not 4; "
    "the two highest values in the arm are the same mouse",
    "The PSCA main effect, which survives at animal level and improves: MHC-II +3.07 (p 0.027)"],
   ["\"The CD73 dissociation holds at both tumor sites\"",
    "Stage 12. At Tu1 the threshold-free test is null (p 0.852) and the depth control is "
    "significant (p 0.009)",
    "A Tu2 claim, with the CD73 depth caveat attached"],
   ["\"The response is not IFN-γ-specific\" <font size='7'>(mine, 23 Nov)</font>",
    "The two Hallmark sets share 73 genes, so they were never an independent test. And "
    "REACTOME_INTERFERON_GAMMA_SIGNALING is 19 genes of constitutive machinery — four "
    "<i>Camk2</i> isoforms — so its failure says nothing",
    "\"Predominantly type II with a minority type-I component\""],
   ["\"Swap the spatial IFN panel for the handoff panel\" <font size='7'>(mine, 23 Nov)</font>",
    "The handoff panel has the same defect from the other side — <i>Irf7</i>, <i>Bst2</i>, "
    "<i>Oasl1</i>, <i>Isg15</i> all replicate in zero of six mono/mac populations",
    "<i>Gbp2, Gbp5, Cxcl9, Irf1, Stat1</i> — decision 2 below"],
   ["RT range-finding from " + C("spp1Analysis/08"),
    "Re-run in true µm it fails its own field control",
    "nothing — do not quote it"]],
  [1.75*inch, 3.0*inch, 2.15*inch], fs=7.4))

st.append(PageBreak())
st.append(P("5. Three decisions waiting on you", "h1"))
st.append(P(
  "None of these is a judgment I should make alone — each trades a defensible methods position "
  "against a cost you have to weigh. They are not independent: <b>1 feeds both of the others, "
  "and 3 should be taken after 2</b>, because the document in question justifies a panel that "
  "may be about to change."))

st.append(P("Decision 1 — depth correction: regress every field, or only the "
            "positively-correlated ones?", "h2"))
st.append(P(f"<i>Open since 16 November. Full working in {C('NOTE_depth_correction.md')}.</i>",
            "note"))
st.append(P(
  "<b>Why there is a decision.</b> Every spatial score exists in two versions — uncorrected, and "
  "with <i>log10(total UMI)</i> regressed out within section. The pipeline currently uses the "
  "regressed version for the fields that matter, but by habit rather than by a stated rule. A "
  "methods section has to declare one, and a reviewer will ask."))
st.append(P(
  "<b>What led here.</b> Nearly every field tracks sequencing depth before correction — |r| from "
  "0.02 to 0.74 — and after regression nothing exceeds 0.22. But <b>the sign splits the panel "
  "into two different problems</b>:"))
st.append(tbl(["", "fields", "what the correlation means", "what regressing costs"],
  [[f"<b><font color='{BAD}'>positive</font></b>",
    "<i>g_Nt5e</i> 0.69, <i>MHCII_msigdb</i> 0.72, <i>cAMP_response</i> 0.48, <i>g_Cd38</i> 0.36",
    "The field is high where there is simply <b>more RNA</b>. <i>g_Nt5e</i> is the worst "
    "offender and the most important field in the adenosine story — it is a single gene, so it "
    "gets CP10k and nothing else",
    "Nothing. There is no competing interpretation"],
   [f"<b><font color='{WARN}'>negative</font></b>",
    "<i>GalphaS</i> −0.74, <i>Cytotoxic_custom</i> −0.51, <i>MHCII_custom</i> −0.49, "
    "<i>IFNg_custom</i> −0.33",
    "Probably <b>real biology</b>. Lymphocytes are small and RNA-poor, tumor cells large and "
    "RNA-rich, so a lymphoid program anti-correlates with per-cell UMI because of what the "
    "cells <i>are</i>",
    "Removes composition signal along with the technical part, and <b>the two cannot be "
    "separated in this design</b>"]],
  [0.65*inch, 1.55*inch, 2.5*inch, 2.2*inch], fs=7.3))
st.append(P("<b>What each choice entails downstream</b>", "h2"))
st.append(tbl(["option", "for the analysis", "for the paper"],
  [["<b>(a) Regress everything</b> <font size='7'>— my recommendation, and the note's</font>",
    "Nothing in the current results changes: the fields that carry claims are already regressed. "
    "The lymphoid panels barely move either way (Jaccard 0.77–0.81 between versions)",
    "<b>One sentence in methods.</b> Removes the argument entirely for the fields where it "
    "matters. The cost you accept: you can never claim an absolute level for the lymphoid "
    "programs, only their location"],
   ["<b>(b) Regress only the positive fields, report both for the lymphoid ones</b>",
    "Every lymphoid figure needs two panels or a supplementary twin. More bookkeeping, same "
    "conclusions",
    "A <b>per-field table</b> in methods plus a justification for the split. More to defend, "
    "but it preserves a composition signal that (a) silently discards"]],
  [1.7*inch, 2.6*inch, 2.6*inch], fs=7.5))
st.append(box("Two things are settled either way",
  f"<b><i>GalphaS</i> must never be used uncorrected.</b> Its uncorrected hot zone is "
  "essentially a map of <i>low</i> sequencing depth (r = −0.74) and the regression moves the "
  "zone almost completely (Jaccard uncorrected-vs-regressed 0.22, against 0.68–0.97 for every "
  "other field). Whatever the uncorrected version measures, it is not G-alpha-s signaling."
  "<br/><br/>"
  f"<b>{C('depth_log10umi')} is published as a control map beside every hot-zone figure.</b> It "
  "costs nothing and it is the first thing a reviewer asks for. Stage 12 is already built this "
  "way — and it caught two results that would otherwise have been reported.<br/><br/>"
  "<b>And note what the decision does not do.</b> Regression reduces the depth association; it "
  "does not remove it. Stage 12 still finds depth × CD73 differing by arm at Tu2 (p 0.019) and "
  "depth × MHC-II at Tu1 (p 0.009) <i>after</i> correction. This decision settles what you "
  "<i>declare</i>, not whether depth is gone.", ACCH))

st.append(PageBreak())
st.append(P("Decision 2 — re-run the spatial IFN field on the five-gene panel as primary?", "h2"))
st.append(P("<i>Open since 24 November. Evidence in " + C("ifn_panel_evidence.pdf") +
            " §10 and " + C("mhcCytotoxExhaustion/09") + " S6–S9.</i>", "note"))
st.append(P(
  "<b>Why there is a decision.</b> The spatial IFN field is scored on eight genes. Notebook 09 "
  "checked each of them against the six mononuclear-phagocyte populations in single cell. "
  "<b>Half the panel does not move.</b> A score is a mean, so three dead genes do not cancel "
  "out — they dilute."))
st.append(tbl(["gene", "replicated in n of 6 mono/mac populations", "mean log2FC",
               "detection in spatial, M1-like", "in current panel", "recommended"],
  [["<b>Gbp2</b>", "<b>6</b>", "3.14", "69.7%", "yes", "<b>yes</b>"],
   ["<b>Gbp5</b>", "<b>6</b>", "2.46", "33.7%", f"<font color='{BAD}'>no</font>", "<b>yes</b>"],
   ["<b>Irf1</b>", "<b>6</b>", "2.24", "47.9%", "yes", "<b>yes</b>"],
   ["<b>Stat1</b>", "<b>6</b>", "1.29", "78.5%", "yes", "<b>yes</b>"],
   ["<b>Cxcl9</b>", "5", "3.58", "76.7%", "yes", "<b>yes</b>"],
   ["Cxcl10", f"<font color='{WARN}'>2</font>", "1.73", "39.3%", "yes", "no"],
   ["Isg15", f"<font color='{BAD}'>0</font>", "0.88", "53.3%", "yes", "no"],
   ["Ifit3", f"<font color='{BAD}'>0</font>", "0.22", "35.2%", "yes", "no"],
   ["Ifit1", f"<font color='{BAD}'>0</font>", "0.28", "9.8%", "yes", "no"]],
  [0.75*inch, 1.75*inch, 0.8*inch, 1.25*inch, 1.0*inch, 1.0*inch], right=(1,2,3), fs=7.4))
st.append(P(
  "<b>What led here — three steps, each correcting the last.</b> (1) The original handoff, "
  f"{C('spatial_handoff_programs.csv')}, recommended a ten-gene ISG core. (2) The spatial "
  "pipeline used a different eight genes and nobody recorded why. (3) Revision 1 of the IFN "
  "document said \"switch to the handoff panel\" — <b>which was also wrong</b>: the handoff list "
  "keeps <i>Isg15</i> and adds <i>Irf7</i>, <i>Bst2</i> and <i>Oasl1</i>, all of which also "
  "replicate in zero of six. Its one real gain is <i>Gbp5</i>. What survives is the "
  "intersection of what actually moves."))
st.append(box("Why canonical ISGs fail here, and why GSEA did not catch it",
  "<i>Isg15</i> is in the leading edge of Hallmark IFN-γ in <b>all nine</b> myeloid populations "
  "and replicates at the gene level in <b>none</b> of them. Leading-edge membership means a gene "
  "helps an aggregate ranking; it does not mean the gene carries individual signal. For a "
  "sparse spatial field, where every gene is scored on its own, that distinction is the whole "
  "game.<br/><br/>"
  "<b>And the two best genes are in neither Hallmark set.</b> <i>Gbp2</i> and <i>Gbp5</i> do not "
  "appear in HALLMARK_INTERFERON_GAMMA_RESPONSE or _ALPHA_RESPONSE — only <i>Gbp3</i> does. "
  "Scoring the published set directly would discard the two strongest genes in the dataset. "
  "<b>This is the documented reason the project keeps a gene-level panel at all</b>, and it is "
  "the argument decision 3 has to carry.", GOOD))
st.append(P("<b>What it costs, and what it buys</b>", "h2"))
st.append(tbl(["", ""],
  [["<b>Cost</b>",
    f"<b><i>Gbp5</i> is not currently scored in the spatial object at all.</b> So this is not a "
    f"re-weighting — it is a re-score: stage 00b (a three-pass stream over the 1.77e9-nonzero "
    f"matrix), then stage 03 (the Gi* parquets, the real bottleneck), then 04, 09, 10, 11, 12 "
    f"for that field. Detection says it will work: 33.7% in M1-like macrophages, comparable to "
    f"<i>Ifit3</i> at 35.2%, and well above <i>Ifit1</i> at 9.8%."],
   ["<b>Buys</b>",
    "A methods section that names a panel with documented provenance, and a field no longer "
    "diluted by three non-responders. <b>Expect the IFN effects to get larger, not smaller.</b>"],
   [f"<b><font color='{WARN}'>Risk worth naming</font></b>",
    "IFN-γ is currently the <b>null arm of the dissociation</b> — \"CD73 avoids MHC-II and "
    "cytotoxic territory but not IFN-γ territory\". A sharper panel could move that null. "
    "Informative either way, but if it moves, <b>the dissociation story needs rewriting</b>, "
    "and that story is currently the spatial figure you were building toward."],
   ["<b>If you decline</b>",
    "Methods has to state that the field was scored on a panel that is not the validated one, "
    "and <i>Gbp5</i> stays out. Defensible if stated — not defensible if left unsaid."]],
  [0.95*inch, 5.95*inch], fs=7.6))

st.append(PageBreak())
st.append(P("Decision 3 — does " + C("panel_provenance.pdf") + " become a methods supplement?",
            "h2"))
st.append(P("<i>Open since 23 November. Take this one after decision 2.</i>", "note"))
st.append(P(
  "<b>Why there is a decision.</b> The paper scores custom, project-derived panels alongside "
  "published MSigDB pathways. A reviewer will ask where the custom panels came from. There are "
  "only three answers: the justification is in the supplement, it is compressed into the methods "
  "text, or the custom panels are dropped in favour of published sets only."))
st.append(P(
  "<b>What led here.</b> Your standing rule is published, peer-reviewed pathways for scoring — "
  "not modules assembled by me. The compromise settled on was: <b>run both, side by side, same "
  f"method</b>, and justify any custom panel in writing, gene by gene. {C('panel_provenance.pdf')} "
  "is that justification and you accepted its format on 16 November. It already carries the "
  "dilution argument, the non-circularity argument (panels derived on single cell, tested on "
  "spatial — different assay, different cells, different library prep) and the depth handling."))
st.append(tbl(["option", "what it entails", "what it costs"],
  [["<b>(a) Make it Supplementary Methods</b>",
    "Strip the project-internal references, fold in whatever decision 1 settles on depth, and "
    "update the gene table for whatever decision 2 settles on the panel. It is already written "
    "at roughly the right length and register",
    "An afternoon, <b>after</b> decisions 1 and 2 — otherwise you will write it twice"],
   ["<b>(b) Compress into main methods</b>",
    "About 200 words: why a 188-gene set dilutes a four-gene effect, why the derivation is not "
    "circular, and that both were run",
    "Loses the gene-by-gene audit trail. Works until a reviewer asks for it, then you need (a) "
    "anyway"],
   [f"<b>(c) Drop the custom panels</b>",
    "Published sets only",
    f"<font color='{BAD}'>Expensive.</font> The single-cell IFN result rests on four of "
    "Hallmark's 188 genes. Averaged against 184 others, most undetected at a median 809 UMI per "
    "cell, a real four-gene effect is pulled toward zero. <b>This dilution is the entire reason "
    "the custom panels exist</b>, and decision 2's table is the measurement of it"]],
  [1.5*inch, 2.9*inch, 2.5*inch], fs=7.5))
st.append(box("The dependency, stated plainly",
  "<b>Decision 1 → decision 2 → decision 3.</b> Decision 1 fixes what \"the field\" means, so "
  "it has to be settled before anything is re-scored. Decision 2 fixes which genes are in it. "
  "Decision 3 writes both of those down for a reviewer. Taking 3 first means writing a "
  "supplement that justifies a panel you are about to replace.<br/><br/>"
  "<b>If you want the cheapest path that is still defensible:</b> answer 1 with \"regress "
  "everything\" (one sentence, nothing in the results moves), answer 2 with \"yes, and keep the "
  "current 8-gene version as a sensitivity check\" (the re-score is the only real cost in the "
  "three), then 3 follows almost for free from the two documents that already exist.", ACCH))

st.append(P("6. What I would do next, in order", "h1"))
st.append(tbl(["", "", "why now"],
  [["1", "<b>Commit.</b> 23–24 November is uncommitted — 1,046 insertions across 7 modified "
    "files plus 12 untracked, including both new notebooks and both regenerated PDFs",
    "It is the only thing here that can be lost"],
   ["2", "<b>Answer decision 1</b> (one line)",
    "Blocks the other two and costs nothing"],
   ["3", "<b>Answer decision 2.</b> If yes, the re-score is a half-day of compute and I can "
    "start it unattended",
    "The longest pole. Everything downstream of the IFN field waits on it"],
   ["4", "<b>Re-run the PSCA contrast with the 31 IEG genes removed</b>",
    f"The immediate-early confound was checked for CAR × RT but <b>never for the PSCA main "
    f"effect</b>, which is the effect the whole story rests on. Cheap, and it is a question a "
    f"reviewer will ask"],
   ["5", "<b>Decision 3</b>, then the figure set",
    "Follows from 1–3"]],
  [0.3*inch, 3.7*inch, 2.9*inch], fs=7.6))

st.append(P("7. Where the working is", "h1"))
st.append(P(
  f"<b>Single cell.</b> {C('ifn_panel_evidence.pdf')} (rev 2, 16 pp) — the full evidence base. "
  f"Notebooks {C('mhcCytotoxExhaustion/02, 03, 05, 06, 09')}; results in "
  f"{C('results/mhc_cytotox/')} and {C('results/mhc_cytotox/09_ifn_myeloid/')}.<br/>"
  f"<b>Spatial.</b> {C('catchup_2026-11-24.pdf')} (rev 2, 15 pp) — the pipeline briefing, with "
  f"§0 as the re-entry table. {C('single_gene_field_methods.pdf')} for how one field is built. "
  f"Stages {C('rtAdvantage/spatialValidation/00–12b')}; the running resume file is "
  f"{C('results/rt_advantage/spatial_validation/_state/STATUS.md')}.<br/>"
  f"<b>Panels and depth.</b> {C('panel_provenance.pdf')} and {C('NOTE_depth_correction.md')} — "
  f"decisions 1 and 3 above.<br/>"
  f"<b>Non-negotiables.</b> {C('code/rtAdvantage/spatialValidation/README.md')} — including the "
  f"two data traps (the same-animal sections, the zero-cell pseudocount)."))

SimpleDocTemplate(str(OUT), pagesize=LETTER,
                  leftMargin=0.85*inch, rightMargin=0.85*inch,
                  topMargin=0.8*inch, bottomMargin=0.85*inch,
                  title="Single cell and spatial - the joined-up picture",
                  author="CAR-T spatial project").build(st, onFirstPage=footer, onLaterPages=footer)
print(f"wrote {OUT}  ({OUT.stat().st_size/1024:.0f} KB)")
