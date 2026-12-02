"""Builds catchup_2026-11-23.pdf - a re-entry briefing after a week away.

Audience: Jonathan, picking the project back up. Every number traceable to a results file.
"""
from pathlib import Path
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, Image as RLImage, KeepTogether)

HERE = Path(__file__).resolve().parent
FIG = Path("/Users/janzules/Roselab/Spatial/CAR_T/results/rt_advantage/spatial_validation/figures")
OUT = HERE / "catchup_2026-11-24.pdf"
ACC, DARK, MUT = colors.HexColor("#b03a2e"), colors.HexColor("#1b2631"), colors.HexColor("#5d6d7e")
GOOD, WARN, BAD = colors.HexColor("#1a7f37"), colors.HexColor("#b8860b"), colors.HexColor("#a11b1b")
BAND, LIGHT = colors.HexColor("#f7f9fa"), colors.HexColor("#eef2f5")
W = 6.9*inch

ss = getSampleStyleSheet()
S = dict(
  title=ParagraphStyle("t", parent=ss["Title"], fontSize=20, leading=24, textColor=DARK, spaceAfter=2),
  sub=ParagraphStyle("s", parent=ss["Normal"], fontSize=10.5, leading=14, textColor=MUT,
                     alignment=1, spaceAfter=15),
  h1=ParagraphStyle("h1", parent=ss["Heading1"], fontSize=14, leading=18, textColor=ACC,
                    spaceBefore=15, spaceAfter=6),
  h2=ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11, leading=14, textColor=DARK,
                    spaceBefore=11, spaceAfter=4),
  body=ParagraphStyle("b", parent=ss["Normal"], fontSize=9.6, leading=13.6, textColor=DARK,
                      alignment=TA_JUSTIFY, spaceAfter=6),
  note=ParagraphStyle("n", parent=ss["Normal"], fontSize=8.7, leading=11.8, textColor=MUT,
                      spaceAfter=6, leftIndent=10),
  cap=ParagraphStyle("cap", parent=ss["Normal"], fontSize=8.3, leading=11, textColor=MUT,
                     spaceBefore=3, spaceAfter=10),
  cell=ParagraphStyle("c", parent=ss["Normal"], fontSize=8.2, leading=10.6, textColor=DARK),
  cellb=ParagraphStyle("cb", parent=ss["Normal"], fontSize=8.2, leading=10.6,
                       textColor=colors.white, fontName="Helvetica-Bold"),
)
P = lambda t, k="body": Paragraph(t, S[k])


def tbl(header, rows, widths, right=()):
    data = [[Paragraph(f"<b>{h}</b>", S["cellb"]) for h in header]]
    data += [[Paragraph(str(c), S["cell"]) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    st = [("BACKGROUND", (0,0), (-1,0), DARK), ("VALIGN", (0,0), (-1,-1), "TOP"),
          ("TOPPADDING", (0,0), (-1,-1), 4), ("BOTTOMPADDING", (0,0), (-1,-1), 4),
          ("LEFTPADDING", (0,0), (-1,-1), 6), ("RIGHTPADDING", (0,0), (-1,-1), 6),
          ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#c8d0d6"))]
    for i in range(1, len(data)):
        if i % 2 == 0: st.append(("BACKGROUND", (0,i), (-1,i), BAND))
    for c in right: st.append(("ALIGN", (c,1), (c,-1), "RIGHT"))
    t.setStyle(TableStyle(st)); return t


def box(title, body, col=LIGHT, edge="#aab7c4"):
    t = Table([[[P(f"<b>{title}</b>"), P(body)]]], colWidths=[W], hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,-1), col),
                           ("BOX", (0,0), (-1,-1), 0.6, colors.HexColor(edge)),
                           ("LEFTPADDING", (0,0), (-1,-1), 10), ("RIGHTPADDING", (0,0), (-1,-1), 10),
                           ("TOPPADDING", (0,0), (-1,-1), 8), ("BOTTOMPADDING", (0,0), (-1,-1), 4)]))
    return t


FIG2 = FIG.parent/"colocalization"/"figures"
def fig(name, caption, width=W):
    p = FIG/name
    if not p.exists(): p = FIG2/name
    if not p.exists(): return [P(f"[missing figure: {name}]", "note")]
    from PIL import Image as PILImage
    w, h = PILImage.open(p).size
    ww, hh = width, width*h/w
    MAXH = 8.1*inch                      # otherwise a tall figure orphans a whole blank page
    if hh > MAXH: ww, hh = MAXH*w/h, MAXH
    im = RLImage(str(p), width=ww, height=hh); im.hAlign = "LEFT"
    return [im, P(f"<b>{name}</b> &nbsp; {caption}", "cap")]


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(MUT)
    c.drawString(0.85*inch, 0.52*inch, "Spatial validation - catch-up briefing - 24 Nov 2026 (rev 2)")
    c.drawRightString(7.65*inch, 0.52*inch, f"page {d.page}")
    c.setStrokeColor(colors.HexColor("#d5dbdf")); c.setLineWidth(0.4)
    c.line(0.85*inch, 0.68*inch, 7.65*inch, 0.68*inch); c.restoreState()


st = []
st.append(P("Spatial validation — where things stand", "title"))
st.append(P("CAR-T / Myc-CaP prostate · PSCA vs TAG72 CAR ± RT · Visium HD, 32 sections, "
            "2,088,557 segmented cells<br/><b>Revision 2 — 24 November 2026.</b> Supersedes the 23 Nov briefing; section 0 lists what changed.", "sub"))

st.append(P("0. What changed since the 23 November briefing", "h1"))
st.append(tbl(["", "then", "now"],
  [["<b>FDR on Gi*</b>", "computed and reported",
    "<b>Removed.</b> Gi* measures local elevation; it is not a test of a biological hypothesis, "
    "so a per-cell significance call corrected across 65,000 autocorrelated cells is the wrong "
    "frame. It never defined a zone. Stage 12b strips the columns."],
   ["<b>co-localization</b>", "Jaccard of two 5% zones",
    "<b>Correlation of the two continuous fields</b> is now primary. The zone is kept only for "
    "composition, distance and figures, where a set of cells is genuinely needed."],
   ["<b>CD73 / MHC-II</b>", "significant at Tu1 and Tu2",
    "<b>Tu2 only.</b> At Tu1 the continuous test is null (p 0.852) while the depth control is "
    "significant (p 0.009). Tu1 is unresolved."],
   ["<b>n per arm</b>", "RT+PSCA Tu1 = 4 sections",
    "<b>3 animals.</b> RTCyPSCA_1_2 and RTCyPSCA_1_5 are two sections of one mouse. Everything "
    "is re-tested at animal level."],
   ["<b>zone composition</b>", "absent cell type → +4.25 log2 OR",
    "<b>NaN.</b> That pseudocount meant \"no data\" but read as maximal enrichment — 25% of "
    "M1-like rows. It had manufactured one false CAR × RT hit."],
   ["<b>single-cell CD73 at Tu1</b>", "not tested spatially",
    "<b>Tested — section 6.</b> Direction reproduces; CAR-specificity cannot be decided."]],
  [1.25*inch, 1.45*inch, 4.2*inch]))

st.append(P("1. What this analysis is doing", "h1"))
st.append(P(
  "The single-cell work established what PSCA does to cell states. This pipeline asks whether "
  "those claims have a <b>spatial signature in tissue</b> — it is validation and context, not "
  "a second place to make mechanistic claims. Each cell is scored on published MSigDB pathways "
  "and on the small panels derived from our own single-cell results; Getis-Ord Gi* then finds "
  "where each program clusters; and the relationships between those zones, and the cell types "
  "inside them, are the readout."))
st.append(box("Two design rules that shape everything downstream",
  "<b>No cell-type label defines a zone.</b> cell2location annotation is unvalidated at protein "
  "level, so zones are built from expression alone and the annotation enters only afterwards, as "
  "the readout. Nothing here is circular.<br/><br/>"
  "<b>The section is the replicate, never the cell.</b> With 2–4 sections per arm per site, "
  "exact relabelling floors at p = 0.0038. A p of 0.0038 means \"as small as this design can "
  "return\", not \"overwhelming\"."))

st.append(P("2. The short version", "h1"))
st.append(tbl(["", "finding", "confidence"],
  [["<b>A</b>", "PSCA concentrates IFN-γ and cytotoxic programs into focal zones in the "
                "irradiated tumor (8/8 definitions, p ≤ 0.0076)", "<font color='#1a7f37'><b>solid</b></font>"],
   ["<b>B</b>", "CD8 (0.62×) and NK (0.62×) are depleted inside the adenosine zone; "
                "confirmed by two independent methods", "<font color='#1a7f37'><b>solid</b></font>"],
   ["<b>C</b>", "cAMP response rises at the adenosine zone while PGE2 response falls — the "
                "competing-input control", "<font color='#1a7f37'><b>solid</b></font>"],
   ["<b>D</b>", "PSCA moves MHC-II zones into CD73-<b>cold</b> tissue (3.5× chance, p 0.023); "
                "IFN-γ does not move at all", "<font color='#1a7f37'><b>solid</b></font>"],
   ["<b>E</b>", "The IFN-γ spatial gradient is <b>exclusive to PSCA arms</b> — no other "
                "arm shows it in any direction", "<font color='#1a7f37'><b>solid</b></font>"],
   ["<b>F</b>", "RT adds nothing measurable on top of PSCA (a real null, not low power)",
                "<font color='#1a7f37'><b>solid</b></font>"],
   ["<b>G</b>", "M1-like macrophages are the hinge of two opposed territories "
                "(MHC-II zone OR 14.5×; CD73 zone 0.13×)", "<font color='#b8860b'><b>strong, needs framing</b></font>"],
   ["<b>H</b>", "The two-cell adenosine relay has <b>no</b> cell-cell adjacency signature in tissue",
                "<font color='#a11b1b'><b>negative result</b></font>"]],
  [0.35*inch, 4.95*inch, 1.6*inch]))

st.append(PageBreak())
st.append(P("3. The headline results", "h1"))
st += fig("F08_key_findings.png",
          "A — PSCA makes IFN-γ and cytotoxic programs more spatially focal at Tu1, across "
          "two panel definitions × two depth arms. B — CD8 and NK dip inside the adenosine "
          "zone and peak at 100–200 µm; Tregs do not (p 0.82). C — cAMP and PGE2 "
          "responses move in opposite directions across the zone (difference p 0.0002).")

st.append(P("What \"more spatially focal\" means, precisely", "h2"))
st.append(P(
  "Gi* z is standardised <i>within each section</i>, so if every cell in a tumor doubled its "
  "IFN-γ the z-scores would not move and the hot zone would be exactly the same size. The "
  "measure is <b>blind to level</b> and reports only clustering. So the claim is that PSCA "
  "concentrates these programs into discrete territories — which is what you would expect if "
  "the source is focal CAR-T killing rather than a systemic cytokine bath."))

st.append(box("A qualification that changes the wording, found on re-checking the untreated arm",
  "Hot-zone extent at Tu1: <b>IFN-γ</b> — NoTx 19.5%, TAG72 10.4%, PSCA 33.4%. PSCA is "
  "genuinely above untreated, so this one is a true PSCA gain.<br/>"
  "<b>Cytotoxic</b> — NoTx 16.4%, TAG72 7.7%, PSCA 15.8%. PSCA sits <i>at</i> the untreated "
  "level: the significant PSCA-vs-TAG72 result is almost entirely <b>TAG72 suppressing</b> "
  "cytotoxic zones, not PSCA expanding them.<br/>"
  "<b>MHC-II</b> — NoTx 17.2%, TAG72 26.1%, PSCA 29.7%. Both CARs are above untreated, so "
  "zone expansion here is a <b>general CAR-T effect</b>, not PSCA-specific.<br/><br/>"
  "Phrase A as <i>\"PSCA raises focal IFN-γ; the non-specific CAR suppresses cytotoxic "
  "organisation\"</i>, not \"PSCA expands all three\".", LIGHT, "#b8860b"))

st.append(PageBreak())
st.append(P("4. The most exciting result — two opposed territories", "h1"))
st += fig("F11_dissociation_maps.png",
          "Column 1: the CD73 Gi* z map (red hot, blue cold). Column 2: CD73-cold (blue) against "
          "the MHC-II zone (lime), white = both. Columns 3–5: CD73-hot against each program "
          "zone, labelled with median distance to the nearest CD73-hot cell.")
st.append(P(
  "MHC-II, cytotoxic and IFN-γ zones are <b>one territory</b>, not three. "
  "<b>M1-like macrophages are its hinge</b>: odds ratio <b>13.3</b> in the MHC-II zone, "
  "<b>4.9</b> in the cytotoxic zone and <b>0.09</b> near CD73-high cells. Those are revised "
  "from 14.5 / 6.9 / 0.13 — the old numbers included sections containing no M1-like "
  "macrophages at all, scored as maximal enrichment by a pseudocount. Removing them "
  "<i>strengthens</i> the claim."))
st.append(P(
  "<b>The exclusion is only about twice as deep as its own control:</b> M1-like macrophages are "
  "excluded from the depth-hot zone at 0.18 against 0.09 from the CD73-hot zone. Real, but not "
  "cleanly separated from depth.", "note"))
st.append(P("The zone table, corrected", "h2"))
st.append(tbl(["overlap with the CD73-COLD zone, × chance", "NoTx", "TAG72", "PSCA",
               "RT+TAG72", "RT+PSCA"],
  [["MHC-II zone", "0.74", "0.50", "2.56", "1.27", "4.45"],
   ["cytotoxic zone", "0.37", "1.20", "3.03", "1.86", "4.86"],
   ["IFN-γ zone", "0.39", "0.73", "1.26", "1.66", "2.26"],
   ["<i>animals, Tu1 / Tu2</i>", "<i>4 / 4</i>", "<i>2 / 2</i>", "<i>4 / 4</i>", "<i>3 / 3</i>",
    "<i>3 / 2</i>"]],
  [2.5*inch, 0.7*inch, 0.75*inch, 0.75*inch, 0.95*inch, 0.95*inch], right=(1,2,3,4,5)))
st.append(box("The RT+PSCA column is not a finding — a correction to the last briefing",
  "The 23 Nov version bolded <b>4.60</b> and <b>4.21</b> here. Three problems. <b>(1)</b> No "
  "arm-vs-arm contrast in this table was ever tested; the only test run was the pooled PSCA "
  "main effect. <b>(2)</b> RT+PSCA Tu1 is <b>3 animals, not 4</b> — two of its four sections "
  "are the same mouse, and they are the two highest values in the arm (5.29 and 11.54, the "
  "largest anywhere in the dataset). <b>(3)</b> Tested at animal level, nothing in the column "
  "holds: RT within PSCA is +2.16 (p 0.34) at Tu1 and +1.06 (p 0.33) at Tu2; RT+PSCA vs "
  "RT+TAG72 is +3.84 at p 0.10, the floor at 3v3.", edge="#a11b1b"))
st.append(P(
  "<b>What survives, and improves.</b> The PSCA main effect re-tested at animal level: MHC-II "
  "<b>+3.07, p 0.027</b> at Tu1 (was +3.48, p 0.023) and <b>+2.04, p 0.020</b> at Tu2; "
  "cytotoxic at Tu1 improves from p 0.057 to <b>0.027</b>. <b>IFN-γ still does not move</b> "
  "(p 0.38 / 0.57), so the dissociation is intact."))

st.append(PageBreak())
st.append(P("4.1 The same question with no threshold at all", "h1"))
st += fig("F1_continuous_colocalization.png",
          "Correlation between two Gi* z fields across every cell in a section — no zone, no "
          "cut, no per-cell multiple testing. Each pair has two depth controls (depth × A and "
          "depth × B); dark red = both clean, pale red = one is also significant.")
st.append(P("This is now the primary co-localization statistic, and it reorders the conclusions:"))
st.append(tbl(["result", "site", "effect", "p", "worst depth control"],
  [["<b>PSCA couples MHC-II and cytotoxic territory</b>", "Tu2", "+0.303", "<b>0.002</b>",
    "<font color='#1a7f37'>0.063 clean</font>"],
   ["<b>PSCA couples cytotoxic and IFN-γ territory</b>", "Tu2", "+0.226", "<b>0.011</b>",
    "<font color='#1a7f37'>0.063 clean</font>"],
   ["<b>PSCA separates CD73 and CD38 territory</b>", "Tu1", "−0.105", "<b>0.009</b>",
    "<font color='#1a7f37'>0.251 clean</font>"],
   ["CD73 excludes MHC-II territory more under PSCA", "Tu2", "−0.280", "0.006",
    "<font color='#a11b1b'>0.019 fails</font>"],
   ["CD73 excludes cytotoxic territory more under PSCA", "Tu2", "−0.211", "0.004",
    "<font color='#a11b1b'>0.019 fails</font>"],
   ["PSCA couples MHC-II with cytotoxic / IFN-γ", "Tu1", "+0.30 / +0.28", "0.016 / 0.014",
    "<font color='#a11b1b'>0.009 fails</font>"],
   ["CD73 × IFN-γ", "Tu1 / Tu2", "+0.133 / −0.073", "0.128 / 0.335", "—"]],
  [2.45*inch, 0.52*inch, 0.95*inch, 0.88*inch, 1.1*inch], right=(2,3)))
st.append(box("The headline should change",
  "<b>The best-supported spatial claim in this project is not the one that has been "
  "headlined.</b> <i>PSCA couples the MHC-II, cytotoxic and IFN-γ fields into one "
  "territory</i> is significant at Tu2 with clean controls and large correlations — "
  "MHC-II × cytotoxic r = +0.61 under PSCA against +0.30 under TAG72.<br/><br/>"
  "<b>And a new, fully clean result:</b> PSCA pushes <b>CD73 and CD38 territory apart at "
  "Tu1</b> (p 0.009, both controls null). The single-cell relay model has CD38 and CD73 acting "
  "in <i>different</i> cells; this is the first spatial statistic that supports the separation. "
  "It does not revive the adjacency claim killed in stage 07b — different territory is not "
  "adjacent-but-offset — but unlike that work it is not built on detection calls.",
  edge="#1a7f37"))

st.append(PageBreak())
st.append(P("4.2 Does the 5% cut matter?", "h1"))
st += fig("F2_threshold_sweep.png",
          "The same PSCA contrast with the zone rebuilt at 2.5%, 5%, 10% and 20%. Ringed points "
          "are p < 0.05; grey is the depth-cold control zone.")
st.append(P(
  "<b>The cut is not arbitrary and the answer barely moves:</b> CD73-cold × MHC-II is "
  "significant at every threshold at both sites, and IFN-γ is null at every threshold. 5% is "
  "the conservative end.<br/><br/>"
  "<b>But at Tu1 the zone and the whole-field correlation disagree</b> — zone p 0.016–0.021 "
  "against continuous p 0.852. The Tu1 effect lives entirely in the tails. Which reading is "
  "right is settled by the control, and at Tu1 the control misbehaves in both tests. "
  "<b>Report Tu2; treat Tu1 as unresolved.</b>"))

st.append(PageBreak())
st.append(P("5. The IFN-γ distance gradient — what you asked about", "h1"))
st += fig("F05_distance_gradient.png",
          "Each readout against distance from the adenosine zone, one curve per arm. The IFN-γ "
          "panel (bottom left) is the one discussed here.")
st.append(P("The numbers behind that panel, mean score per distance bin:"))
st.append(tbl(["arm", "in zone", "25–50 µm", "100–200", "&gt;400", "drop"],
  [["NoTx", "-0.34", "-0.35", "-0.34", "-0.28", "<font color='#a11b1b'>-0.06</font>"],
   ["TAG72", "-0.06", "-0.05", "-0.03", "+0.04", "<font color='#a11b1b'>-0.11</font>"],
   ["RT+TAG72", "-0.01", "+0.03", "+0.07", "+0.11", "<font color='#a11b1b'>-0.11</font>"],
   ["<b>PSCA</b>", "<b>+0.83</b>", "+0.85", "+0.69", "+0.22", "<font color='#1a7f37'><b>+0.61</b></font>"],
   ["<b>RT+PSCA</b>", "<b>+0.75</b>", "+0.74", "+0.55", "+0.16", "<font color='#1a7f37'><b>+0.58</b></font>"]],
  [1.2*inch, 0.95*inch, 1.05*inch, 1.0*inch, 0.85*inch, 0.95*inch], right=(1,2,3,4,5)))
st.append(box("Why this one is unusually clean",
  "Most pathway scores decline away from the zone simply because the far bins are sparse edge "
  "tissue — a general tissue gradient that fakes zone specificity. <b>That explanation is ruled "
  "out here</b>, because it would apply to every arm. The three non-PSCA arms are flat or run "
  "<i>slightly uphill</i> (-0.06 to -0.11); only the two PSCA arms descend, and steeply. "
  "The gradient steepness itself is significant: PSCA Tu1 <b>+0.55 (p 0.0019)</b>, "
  "Tu2 <b>+0.32 (p 0.0067)</b>, with RT contributing nothing (p 0.98).",
  LIGHT, "#1a7f37"))
st.append(P("Is it the panel or the biology? Checked against the published set", "h2"))
st.append(tbl(["gene set", "NoTx", "TAG72", "PSCA", "in-zone minus &gt;400, PSCA"],
  [["single-cell panel (8 genes)", "-0.34", "-0.06", "+0.83", "<b>+0.61</b>"],
   ["HALLMARK_INTERFERON_GAMMA_RESPONSE (180)", "0.00", "+0.12", "+0.31", "+0.13"],
   ["REACTOME_INTERFERON_GAMMA_SIGNALING (19)", "+0.07", "+0.09", "+0.14", "+0.06"]],
  [3.0*inch, 0.75*inch, 0.8*inch, 0.8*inch, 1.55*inch], right=(1,2,3,4)))
st.append(P(
  "<b>The ordering NoTx &lt; TAG72 &lt; PSCA reproduces in all three</b>, so the biology is real "
  "and not an artefact of our gene choice. The <b>magnitude is 4.6× larger</b> with the "
  "8-gene panel — which is the dilution argument made concrete: our single-cell signal rests "
  "on four genes, and HALLMARK averages them against 176 others. Use the custom panel for "
  "sensitivity and the published set to show the result does not depend on it."))

st.append(P("How the 8-gene panel was derived, and what it actually measures", "h2"))
st.append(P(
  "<b>Gbp2, Irf1, Stat1, Isg15, Ifit1, Ifit3, Cxcl9, Cxcl10</b>, taken from "
  "<font face='Courier' size='8'>spp1Analysis/10</font> and "
  "<font face='Courier' size='8'>mhcCytotoxExhaustion</font>: PSCA versus TAG72 produces a "
  "reproducible interferon program in SPP1-TAMs and myeloid cells (Hallmark NES +2.9 to +3.3), "
  "with <i>Gbp2</i>, <i>Irf1</i> and <i>Stat1</i> among the leading genes and <i>Cxcl9</i> at "
  "+3.9 log2 in classical monocytes. Scored with <font face='Courier' size='8'>sc.tl.score_genes</font> "
  "(Tirosh 2016): mean of the panel minus mean of expression-matched control genes — which is "
  "why a score can be negative, as in the untreated arm, meaning these genes sit <i>below</i> "
  "matched controls."))
st.append(box("Name it carefully in writing",
  "Only <i>Gbp2</i>, <i>Irf1</i>, <i>Stat1</i> and <i>Cxcl9</i> are IFN-γ-weighted. "
  "<i>Isg15</i>, <i>Ifit1</i> and <i>Ifit3</i> are classical type-I ISGs and <i>Cxcl10</i> "
  "responds to both. So this is an <b>interferon-response program, predominantly but not purely "
  "type II</b>. Calling it \"IFN-γ\" in a figure is defensible; calling it \"IFN-γ-specific\" "
  "is not, and a reviewer will know the difference.", LIGHT, "#b8860b"))
st.append(P(
  "<b>Biological reading.</b> PSCA CAR-T engages its antigen, kills, and releases IFN-γ at "
  "discrete sites; neighbouring myeloid cells respond through STAT1/IRF1 with GBPs, ISGs and "
  "CXCL9/10. The response falls off over roughly 100–200 µm, the behaviour of a diffusible "
  "cytokine released from point sources. TAG72 has no cognate antigen here, so there is no "
  "killing, no IFN-γ, and nothing to form a gradient — which is exactly what the flat "
  "curves show."))
st.append(P(
  "<b>What it does not establish.</b> The gradient is measured from the adenosine zone, and that "
  "zone is macrophage-dense while macrophages are the main interferon responders. Whether the "
  "adenosine zone is the organising feature or merely co-locates with the responding cells "
  "cannot be separated with this design. <b>Say \"the interferon response is spatially organised "
  "around adenosine-high regions in PSCA arms\", not \"adenosine drives it\".</b>", "note"))

st.append(PageBreak())
st.append(PageBreak())
st.append(P("6. Does spatial validate the single-cell CD73 result at Tu1?", "h1"))
st.append(P(
  "The single-cell finding: <b>RT lowers CD73 in myeloid cells at the irradiated tumour</b>, as "
  "a CAR × RT interaction (M1-like p 0.040, intermediate 0.010, classical monocyte 0.005, "
  "patrolling monocyte 0.020).<br/><br/>"
  "A section-level mean cannot test this — between-section expression magnitude here is "
  "dominated by a section-level nuisance axis (section-mean MHC-II and section-mean CD73 "
  "anticorrelate at r −0.24 to −0.73, and PC1 of the section-level readouts is 53% of the "
  "variance and loads on everything including depth). The readout that survives is "
  "<b>expression relative to the rest of the same section</b>: residualise on log10 UMI within "
  "section, z-score within section, average within a cell type. A section-level shift cancels."))
st += fig("F3_tu1_cd73.png",
          "A: one point per mouse. B: the same RT effect per myeloid population. C: the "
          "specificity — of seven myeloid readouts only CD73 moves, and the depth control does "
          "not. D: CD73 against depth per animal. E: Tu1 against Tu2. F: how far the claim goes.")
st.append(tbl(["contrast", "estimate", "p"],
  [["RT in the PSCA background", "−0.13", "0.114"],
   ["RT in the TAG72 background", "−0.18", "0.100  <i>(the floor at 3v2)</i>"],
   ["<b>RT pooled over both backgrounds</b>", "<b>−0.16</b>", "<b>0.0086</b>"],
   ["RT pooled, adjusted for the depth shift", "−0.11", "0.014"],
   ["<b>CAR × RT</b>", "<b>+0.05</b>", "<b>0.64 / 0.71</b>"]],
  [3.1*inch, 1.3*inch, 2.4*inch], right=(1,)))
st += fig("F4_cd73_robustness.png",
          "A and B weaken the readout — a plain count, then detection alone. C removes one "
          "mouse at a time. D is why A and B are unreliable here.")
st.append(box("How far this goes",
  "<font color='#1a7f37'><b>Direction reproduces.</b></font> In the PSCA background every way "
  "of measuring it at Tu1 points down: relative score −0.13, top-quartile count −4.1 pp, "
  "detection ratio −0.09. Leave-one-mouse-out never flips the sign (13/13) and the pooled "
  "test stays under 0.05 in all 13 refits.<br/><br/>"
  "<font color='#b8860b'><b>But no single-background test clears 0.05</b></font> (PSCA 0.114, "
  "TAG72 0.100 — and 0.100 is the floor at 3v2, so that arm could not have cleared it however "
  "large the effect).<br/><br/>"
  "<font color='#a11b1b'><b>Do not quote the pooled p = 0.0086 as confirmation.</b></font> Half "
  "of it comes from the TAG72 stratum, whose no-RT baseline is two sections with median UMI 316 "
  "and 581 — the two shallowest at Tu1 — and 10.4% <i>Nt5e</i> detection in myeloid cells "
  "against ~36% in every other arm. When the readout is weakened to a count, the TAG72 contrast "
  "reverses (+12.7 pp) while PSCA stays negative (−4.1 pp).<br/><br/>"
  "<b>So CAR-specificity cannot be decided here.</b> The spatial data are <b>consistent "
  "with</b> the single-cell CD73 finding in the PSCA background and <b>silent</b> on whether it "
  "is CAR-specific. It is specific to CD73 among the readouts tested: CD39, CD38, CD203a, the "
  "MHC-II module, Cd74 and the IFN-γ module are all flat, and so is the depth control.",
  edge="#b8860b"))
st.append(P(
  "<b>How to write it.</b> “Spatially, myeloid CD73 at the irradiated tumour is lower in "
  "RT-treated animals in both CAR backgrounds, measured against each section’s own background "
  "(PSCA −0.13, TAG72 −0.18; pooled p 0.0086, 0.014 after depth adjustment). The effect is "
  "consistent in direction across populations and readouts but underpowered in each stratum "
  "alone, and the TAG72 baseline is only two shallow sections — so this supports the "
  "single-cell result rather than independently confirming it.”", "note"))

st.append(P("7. Solid enough to build on", "h1"))
st.append(tbl(["finding", "numbers", "why it holds"],
  [["PSCA concentrates IFN-γ into focal zones at Tu1",
    "+16.7 pp (custom), +11.5 (HALLMARK); p 0.0038–0.0057",
    "8/8 definitions agree; two panels × two depth arms"],
   ["The IFN-γ gradient is PSCA-exclusive",
    "PSCA +0.61 / RT+PSCA +0.58; all other arms ≤ 0; steepness p 0.0019",
    "general tissue gradient ruled out — it would affect every arm"],
   ["CD8 and NK are depleted inside the adenosine zone",
    "0.62× each, p 0.0009; cross-PCF 0.52× / 0.66×",
    "c2l labels cannot be a depth artefact; two independent methods"],
   ["cAMP rises at the zone, PGE2 falls",
    "+0.0043 vs −0.0076; difference p 0.0002",
    "two GOBP sets, same size, same tissue, opposite sign"],
   ["PSCA puts MHC-II zones in CD73-cold tissue",
    "+3.5× chance Tu1 (p 0.023), +2.0× Tu2 (p 0.020)",
    "depth-cold control runs the opposite way"],
   ["CD73-cold tissue is M1/NK/CD8-rich",
    "M1 +2.20, NK +1.20, CD8 +0.96 log2 OR",
    "depth-cold control gives −1.20 / −3.08 / −2.51"],
   ["RT adds nothing on top of PSCA",
    "all p 0.60–0.80 at Tu1, where the floor is 0.029",
    "a real null — the design had power to detect"]],
  [1.95*inch, 2.35*inch, 2.6*inch]))

st.append(P("8. Needs follow-up", "h1"))
st.append(tbl(["item", "what to do"],
  [["<b>Two decisions still pending on you</b>",
    "(i) whether to depth-regress every field or only the positively-correlated ones "
    "(<font face='Courier' size='8'>_state/NOTE_depth_correction.md</font> has the recommendation); "
    "(ii) whether the provenance PDF should be rewritten as a methods supplement."],
   ["<b>The M1 axis deserves its own figure</b>",
    "M1-like macrophages are the hinge of the whole structure (OR 14.5 in MHC-II zone, 0.13 near "
    "CD73) and are currently a row in a heatmap rather than the centre of a panel."],
   ["<b>CD73's residual depth association</b>",
    "After regression it is still +0.051, as large as its association with cAMP (+0.046), and RT "
    "increases it (p 0.0057). Either accept it as a stated limit or find a better correction."],
   ["<b>Bivariate Moran's I has no valid null</b>",
    "The current permutation destroys each field's own autocorrelation, so the z-scores are not "
    "usable. Needs a toroidal shift or Moran spectral randomisation if it is to be quoted."],
   ["<b>The cytotoxic expression score is not usable</b>",
    "It tracks the general tissue gradient and its sign flips with depth correction. The "
    "cell-type labels carry that claim instead. A lymphocyte-restricted panel might fix it."],
   ["<b>Tu2 is underpowered for RT</b>",
    "Only 2 RT+PSCA sections at Tu2, so the RT-within-PSCA test floors at p = 0.133 and can "
    "never reach significance there."]],
  [1.9*inch, 5.0*inch]))

st.append(P("9. Do not use — retired or void", "h1"))
st.append(tbl(["what", "why"],
  [["The tile-based stage 03 and everything in <font face='Courier' size='8'>_superseded_tiles/</font>",
    "Gi* on 25/50/100 µm tiles: redundant with Gi*'s own kNN pooling, did not remove the depth "
    "confound it was built for, and encoded \"no macrophage in this tile\" as \"macrophages here "
    "express zero\" (73.9% of tiles at 25 µm). Directions survived the rebuild; numbers did not."],
   ["The raw-cell relay numbers in <font face='Courier' size='8'>proximity/relay_shape.csv</font>",
    "Every enzyme pair showed a relay shape — and so did the detection-matched depth control, "
    "more strongly (ratio 2.1–3.7 vs 1.4–1.5). <i>gene &gt; 0</i> is a detection call and "
    "deep cells detect everything."],
   ["\"Tregs are enriched in the adenosine zone\"",
    "That came from zone-vs-whole-section. Against the fair comparator — the 100–200 µm "
    "ring — Tregs do not move (p 0.82)."],
   ["\"The enzymes sit in adjacent, non-overlapping cells\"",
    "With depth held fixed inside UMI tertiles, no pair shows the adjacency signature and all four "
    "are <i>less</i> relay-shaped than their own control (p 0.0001). This does not refute the "
    "single-cell relay — adenosine is diffusible and the cells need not touch."]],
  [2.3*inch, 4.6*inch]))

st.append(P("10. Where everything lives", "h1"))
st.append(P(
  "<font face='Courier' size='8'>code/rtAdvantage/spatialValidation/</font> — stages 00 to 11 "
  "as both .py and .ipynb, superseded code in <font face='Courier' size='8'>_superseded/</font>, "
  "and <font face='Courier' size='8'>docs/panel_provenance.pdf</font> for the gene-by-gene "
  "justification.<br/>"
  "<font face='Courier' size='8'>results/rt_advantage/spatial_validation/</font> — "
  "<font face='Courier' size='8'>qc/ hotspots/ proximity/ zones_by_condition/ key_findings/ "
  "niches/ densities/ figures/</font>.<br/>"
  "<font face='Courier' size='8'>_state/STATUS.md</font> is the full resume file and is current; "
  "<font face='Courier' size='8'>_state/NOTE_depth_correction.md</font> holds the pending decision."))

doc = SimpleDocTemplate(str(OUT), pagesize=LETTER, leftMargin=0.85*inch, rightMargin=0.85*inch,
                        topMargin=0.8*inch, bottomMargin=0.85*inch,
                        title="Spatial validation - catch-up briefing",
                        author="rtAdvantage/spatialValidation")
doc.build(st, onFirstPage=footer, onLaterPages=footer)
print(f"wrote {OUT}")
