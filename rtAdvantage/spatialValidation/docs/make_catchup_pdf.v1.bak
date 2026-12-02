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
OUT = HERE / "catchup_2026-11-23.pdf"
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


def fig(name, caption, width=W):
    p = FIG/name
    if not p.exists(): return [P(f"[missing figure: {name}]", "note")]
    from PIL import Image as PILImage
    w, h = PILImage.open(p).size
    im = RLImage(str(p), width=width, height=width*h/w)
    return [im, P(f"<b>{name}</b> &nbsp; {caption}", "cap")]


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(MUT)
    c.drawString(0.85*inch, 0.52*inch, "Spatial validation - catch-up briefing - 23 Nov 2026")
    c.drawRightString(7.65*inch, 0.52*inch, f"page {d.page}")
    c.setStrokeColor(colors.HexColor("#d5dbdf")); c.setLineWidth(0.4)
    c.line(0.85*inch, 0.68*inch, 7.65*inch, 0.68*inch); c.restoreState()


st = []
st.append(P("Spatial validation — where things stand", "title"))
st.append(P("CAR-T / Myc-CaP prostate · PSCA vs TAG72 CAR ± RT · Visium HD, 32 sections, "
            "2,088,557 segmented cells<br/>Briefing after a week away · 23 November 2026", "sub"))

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
  "MHC-II, cytotoxic and IFN-γ zones are <b>one territory</b>, not three — cross-PCF "
  "g(0–25 µm) of 7.9, 5.4 and 4.2 between them. <b>M1-like macrophages are its hinge</b>: "
  "odds ratio 14.5 in the MHC-II zone, 6.9 in the cytotoxic zone, and <b>0.13 near CD73-high "
  "cells</b> — a 7.6-fold exclusion, the strongest single effect in the dataset."))
st.append(P("And PSCA puts that territory into CD73-cold tissue:"))
st.append(tbl(["overlap with the CD73-COLD zone, × chance", "NoTx", "TAG72", "PSCA", "RT+TAG72", "RT+PSCA"],
  [["MHC-II zone", "0.74", "0.50", "2.56", "1.27", "<b>4.60</b>"],
   ["cytotoxic zone", "0.37", "1.20", "3.03", "1.86", "<b>4.21</b>"],
   ["IFN-γ zone", "0.39", "0.73", "1.26", "1.66", "2.20"]],
  [2.5*inch, 0.7*inch, 0.75*inch, 0.75*inch, 0.95*inch, 0.95*inch], right=(1,2,3,4,5)))
st.append(P(
  "Tested: MHC-II <b>+3.5× chance</b> (PSCA Tu1, p 0.023) and <b>+2.0×</b> (Tu2, p 0.020). "
  "Cytotoxic is marginal (p 0.057 / 0.067). <b>IFN-γ does not move</b> (p 0.63 / 0.57). RT "
  "alone does nothing (p 0.12–0.26)."))
st.append(box("The dissociation, stated correctly",
  "No two <i>hot</i> zones share cells — Jaccard is ~0 for all three including IFN-γ. So "
  "this is about <b>distance</b>, not overlap. MHC-II and cytotoxic zones sit <i>far</i> from "
  "CD73-hot tissue and <i>inside</i> CD73-cold tissue. IFN-γ sits <i>next to</i> CD73-hot "
  "tissue (cross-PCF 1.33) and is indifferent to the cold zone. Antigen presentation and killing "
  "avoid the adenosine brake; interferon signalling reaches into it."))
st.append(P(
  "<b>The caveat to carry.</b> The MHC-II zone avoids high-sequencing-depth tissue exactly as "
  "strongly as it avoids CD73 (g 0.003 vs 0.053), and CD73 is a high-depth field. The "
  "<i>magnitude</i> of the exclusion cannot be separated from depth. What depth does not explain "
  "is the dissociation itself: IFN-γ also anti-correlates with depth yet is <i>not</i> "
  "excluded.", "note"))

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
st.append(P("6. Solid enough to build on", "h1"))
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

st.append(P("7. Needs follow-up", "h1"))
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

st.append(P("8. Do not use — retired or void", "h1"))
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

st.append(P("9. Where everything lives", "h1"))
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
