"""Builds single_gene_field_methods.pdf - how a single-gene spatial field is built, what the
normalization does to it, and why Gi* pooling is what makes it usable.

Audience: the lab, and a future methods reviewer.
"""
from pathlib import Path
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, Preformatted)

OUT = Path(__file__).resolve().parent / "single_gene_field_methods.pdf"
ACC, DARK, MUT = colors.HexColor("#b03a2e"), colors.HexColor("#1b2631"), colors.HexColor("#5d6d7e")
BAND, LIGHT = colors.HexColor("#f7f9fa"), colors.HexColor("#eef2f5")
W = 6.9*inch
ss = getSampleStyleSheet()
S = dict(
  title=ParagraphStyle("t", parent=ss["Title"], fontSize=19, leading=23, textColor=DARK, spaceAfter=2),
  sub=ParagraphStyle("s", parent=ss["Normal"], fontSize=10.5, leading=14, textColor=MUT,
                     alignment=1, spaceAfter=15),
  h1=ParagraphStyle("h1", parent=ss["Heading1"], fontSize=13.5, leading=17, textColor=ACC,
                    spaceBefore=15, spaceAfter=6),
  h2=ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11, leading=14, textColor=DARK,
                    spaceBefore=11, spaceAfter=4),
  body=ParagraphStyle("b", parent=ss["Normal"], fontSize=9.6, leading=13.6, textColor=DARK,
                      alignment=TA_JUSTIFY, spaceAfter=6),
  note=ParagraphStyle("n", parent=ss["Normal"], fontSize=8.7, leading=11.8, textColor=MUT,
                      spaceAfter=6, leftIndent=10),
  code=ParagraphStyle("code", parent=ss["Code"], fontSize=8, leading=10.4, textColor=DARK,
                      backColor=BAND, borderPadding=6, spaceAfter=8),
  cell=ParagraphStyle("c", parent=ss["Normal"], fontSize=8.2, leading=10.6, textColor=DARK),
  cellb=ParagraphStyle("cb", parent=ss["Normal"], fontSize=8.2, leading=10.6,
                       textColor=colors.white, fontName="Helvetica-Bold"))
P = lambda t, k="body": Paragraph(t, S[k])

def tbl(header, rows, widths, right=()):
    data = [[Paragraph(f"<b>{h}</b>", S["cellb"]) for h in header]]
    data += [[Paragraph(str(c), S["cell"]) for c in r] for r in rows]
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
                           ("BOX",(0,0),(-1,-1),0.6,colors.HexColor(edge)),
                           ("LEFTPADDING",(0,0),(-1,-1),10), ("RIGHTPADDING",(0,0),(-1,-1),10),
                           ("TOPPADDING",(0,0),(-1,-1),8), ("BOTTOMPADDING",(0,0),(-1,-1),4)]))
    return t

def footer(c, d):
    c.saveState(); c.setFont("Helvetica",7.5); c.setFillColor(MUT)
    c.drawString(0.85*inch, 0.52*inch, "Single-gene spatial fields - methods")
    c.drawRightString(7.65*inch, 0.52*inch, f"page {d.page}")
    c.setStrokeColor(colors.HexColor("#d5dbdf")); c.setLineWidth(0.4)
    c.line(0.85*inch, 0.68*inch, 7.65*inch, 0.68*inch); c.restoreState()

st = []
st.append(P("How a single-gene spatial field is built", "title"))
st.append(P("What CP10k does to a sparse gene, what the depth regression can and cannot fix, "
            "and why Gi* pooling is the step that makes the field usable<br/>"
            "Worked throughout on <b>Nt5e</b> (CD73) in section CyPSCA_1_3 · "
            "33,085 segmented cells", "sub"))

st.append(P("1. Why this document exists", "h1"))
st.append(P(
  "Pathway scores go through <font face='Courier' size='8'>sc.tl.score_genes</font>, which "
  "subtracts expression-matched control genes and absorbs a good deal of technical variation. "
  "<b>A single gene has no panel to average and no control to subtract.</b> CD73 is the most "
  "important single-gene field in this project and the most exposed to that difference, so the "
  "chain from raw count to Gi* z is written out here in full, with the failure modes named."))

st.append(P("2. The chain, with every step verified", "h1"))
st.append(P("<b>Step 1 — the per-cell value.</b> <font face='Courier' size='8'>g_Nt5e</font> is "
            "read from the zarr <font face='Courier' size='8'>X</font> matrix, which is "
            "<font face='Courier' size='8'>normalize_total(target_sum=1e4)</font> followed by "
            "<font face='Courier' size='8'>log1p</font>. Confirmed directly: expm1 row sums equal "
            "10000.0 exactly. Raw counts are used only to compute total UMI."))
st.append(P(
  "Reconstructed from counts for the single highest-valued cell in the section as a check:<br/>"
  "<font face='Courier' size='8'>1 Nt5e count / 68 total UMI &rarr; log1p(1/68 × 10⁴) = "
  "4.9976</font> &nbsp;|&nbsp; stored value <font face='Courier' size='8'>4.9976</font>.", "note"))
st.append(tbl(["property of g_Nt5e in CyPSCA_1_3", "value"],
  [["cells", "33,085"], ["zero-valued", "<b>69.6%</b>"],
   ["non-zero range", "0.853 – 4.998"], ["mean over all cells", "0.7247"]],
  [4.4*inch, 2.5*inch], right=(1,)))

st.append(P("<b>Step 2 — the depth-regressed twin.</b> Within each section, fit "
            "<font face='Courier' size='8'>g_Nt5e ~ a + b·log10(total UMI)</font> across all "
            "cells and replace the value with its residual plus the section mean, so units stay "
            "comparable.", "body"))
st.append(tbl(["", "value"],
  [["slope <i>b</i>", "1.285"], ["correlation with log UMI, before", "<b>+0.403</b>"],
   ["correlation with log UMI, after", "0.000"],
   ["section mean, before → after", "0.7247 → 0.7247 (unchanged by construction)"]],
  [4.4*inch, 2.5*inch]))
st.append(P("Single genes receive <b>no control-gene subtraction</b> — that applies only to "
            "<font face='Courier' size='8'>score_genes</font> panels — so CP10k plus this "
            "regression is the entire correction.", "note"))

st.append(P("<b>Step 3 — Getis-Ord Gi*.</b> The project's own implementation, not PySAL: "
            "binary k-nearest-neighbour weights with self included, computed within section.", "body"))
st.append(Preformatted(
  "local = v[idx].sum(axis=1)          # idx = (n, k+1) neighbour indices, self included\n"
  "z     = (local - v.mean()*sw) / (v.std(ddof=0) * sqrt((n*sw - sw**2) / (n-1)))",
  S["code"]))
st.append(P("Worked example, the hottest cell in CyPSCA_1_3 at k = 25 (sw = 26):"))
st.append(tbl(["quantity", "value"],
  [["sum of v over its 26 cells", "74.122"],
   ["expected under randomness, x̄·sw", "18.843"],
   ["sd of that sum", "5.342"],
   ["<b>z</b>", "<b>(74.122 − 18.843) / 5.342 = 10.35</b>"]],
  [4.4*inch, 2.5*inch], right=(1,)))
st.append(P("Reproduces the stored <font face='Courier' size='8'>z__g_Nt5e__dreg</font> exactly. "
            "Tail probabilities are then taken from a saddlepoint approximation, not from this z "
            "— see section 5.", "note"))

st.append(PageBreak())
st.append(P("3. What CP10k does to a sparse gene", "h1"))
st.append(box("The failure mode, in one comparison",
  "A cell with <b>68 UMI and one Nt5e count</b> scores <b>5.00</b>.<br/>"
  "A cell with <b>3,000 UMI and ten Nt5e counts</b> scores <b>3.5</b>.<br/><br/>"
  "The shallow cell scores higher on ten times less evidence. Per cell, that is noise, and it is "
  "not an edge case we constructed — that 68-UMI cell <i>is</i> the single highest value in "
  "the section.", "#b8860b"))
st.append(P(
  "Dividing by library size is the right thing to do on average and the wrong thing to do in the "
  "tail. At one count the estimate of a rate has essentially no precision, and CP10k multiplies "
  "that imprecision by 10⁴/total. Section median UMI here is 809, but the distribution runs "
  "down to the tens, and those cells generate the most extreme values in the field."))

st.append(P("Two opposing depth effects, and which one wins", "h2"))
st.append(tbl(["effect", "direction", "acts on"],
  [["<b>Detection</b> — a deeper cell is more likely to register any count at all",
    "deeper → <b>higher</b>", "the 69.6% of cells at zero"],
   ["<b>Amplification</b> — CP10k turns one count in a shallow cell into a large value",
    "shallower → higher", "only the cells already non-zero"]],
  [3.5*inch, 1.6*inch, 1.8*inch]))
st.append(P(
  "The measured slope is <b>+1.285 with r = +0.403</b>, so <b>detection dominates</b>: on balance, "
  "deeper cells score higher. That is expected when 70% of cells are zero — most of the "
  "depth signal lives in whether a gene is seen at all, not in how large its normalized value is "
  "once seen. Amplification still shapes the extreme tail, which is where the single highest "
  "value came from."))

st.append(P("4. What the depth regression fixes, and what it does not", "h1"))
st.append(tbl(["", "handled?"],
  [["The <b>mean</b> trend of value against depth",
    "<font color='#1a7f37'><b>yes</b></font> — r goes from +0.403 to 0.000"],
   ["The <b>per-cell variance</b> contributed by shallow cells",
    "<font color='#a11b1b'><b>no</b></font> — it is a mean correction, not a variance one"],
   ["<b>Curvature</b>, if value-vs-depth is not a straight line",
    "<font color='#a11b1b'><b>no</b></font> — a linear fit leaves any curvature in the residual"],
   ["<b>Residual structure</b> after correction",
    "<font color='#b8860b'><b>partly</b></font> — CD73's bivariate Moran's I with depth is "
    "still +0.051 after regression, as large as its association with cAMP (+0.046)"]],
  [4.3*inch, 2.6*inch]))

st.append(P("5. Pooling is the step that makes the field usable", "h1"))
st.append(box("The point",
  "The 68-UMI cell with one count contributes <b>one twenty-sixth</b> of one neighbourhood sum. "
  "It cannot, by itself, create a hot zone. Gi* is not a smoothing convenience applied after the "
  "fact — at this depth it is <b>the measurement</b>. The per-cell value is an input to it, "
  "not a result to be read on its own.", "#1a7f37"))
st.append(P(
  "This is why the analysis is built on segmented cells with Gi* over their k nearest neighbours "
  "rather than on per-cell values, and it is the reason a tile grid was rejected: Gi*'s kNN is "
  "already the pooling, and tiling on top of it pools twice on a grid that respects neither "
  "tissue boundary nor cell identity."))
st.append(P("Pooling also sets where each gene becomes interpretable", "h2"))
st.append(tbl(["gene", "detection", "expected positives in a k=10 / 25 / 50 neighbourhood"],
  [["<b>Nt5e</b> (CD73)", "37.7%", "4.1 / 9.8 / 19.2 — interpretable at every k"],
   ["Entpd1 (CD39)", "9.6%", "1.1 / 2.5 / 4.9"],
   ["Cd38", "7.6%", "0.8 / 2.0 / 3.9"],
   ["<b>Enpp1</b> (CD203a)", "0.81%", "<b>0.09 / 0.21 / 0.41</b> — a local <i>rate</i>, not an "
    "expression hotspot; not interpretable at k=10"]],
  [1.5*inch, 1.0*inch, 4.4*inch]))

st.append(P("6. The null, and why the usual one fails here", "h1"))
st.append(P(
  "The classic Gi* z assumes the local sum is approximately normal. On a sparse, skewed field it "
  "is not. At k = 25 the normal approximation calls <b>1.80%</b> of cells hot for <i>Entpd1</i> "
  "where the exact relabelling null gives <b>0.09%</b> — a 21-fold overstatement."))
st.append(P(
  "Monte Carlo is not a usable substitute either. With 200,000 draws the smallest returnable p is "
  "5×10⁻⁶, while Benjamini-Hochberg over ~65,000 cells needs p &lt; 8×10⁻⁷ "
  "for even the top cell. It therefore reports 0.00% hot for <i>Cd38</i>, <i>Enpp1</i>, "
  "<i>Adora2a</i> and <i>Adora2b</i> — a property of the simulation, not of the tissue."))
st.append(P(
  "Tails are therefore computed by <b>saddlepoint approximation (Lugannani-Rice)</b> on the exact "
  "empirical cumulant generating function of each section's values. Under relabelling with fixed "
  "k the null distribution of the local sum is identical for every cell, so it only has to be "
  "characterised once per section, field and k. Validated against Monte Carlo over the range "
  "where Monte Carlo is valid: log₁₀ RMSE 0.009–0.022, median ratio 1.0000 "
  "(<font face='Courier' size='8'>hotspots/saddlepoint_vs_mc.csv</font>)."))
st.append(P(
  "<b>FDR still does not define zones.</b> Even with a correct null, BH over ~65,000 "
  "autocorrelated cells requires the most extreme cell to be roughly 20× beyond its own null "
  "expectation, which a gene detected in 0.8% of cells cannot reach. Zones are therefore the "
  "<b>top 5% of Gi* z within section</b> — descriptive, equal-sized, and comparable across "
  "fields. All treatment inference runs on the section as the unit, by exact relabelling.", "note"))

st.append(P("7. What a reader should take from this", "h1"))
st.append(P(
  "&bull; <b>The field is log1p(CP10k), per cell, optionally depth-regressed.</b> Never counts, "
  "never binarised.<br/>"
  "&bull; <b>No single cell's value should be read on its own</b> at this depth. The per-cell "
  "value is an input to Gi*, not a result.<br/>"
  "&bull; <b>The depth regression is a mean correction.</b> It removes the trend, not the "
  "variance, and CD73 retains a measurable depth association afterwards that must be stated "
  "wherever CD73 is claimed.<br/>"
  "&bull; <b>The neighbourhood size sets what is interpretable.</b> Report k in microns "
  "(k = 10 → 19 µm, 25 → 30 µm, 50 → 42 µm median radius) and do not "
  "read a 0.8%-detection gene at k = 10.<br/>"
  "&bull; <b>Sparse fields need a sparse-aware null.</b> Normal approximation overstates; Monte "
  "Carlo under-resolves; saddlepoint does neither."))

doc = SimpleDocTemplate(str(OUT), pagesize=LETTER, leftMargin=0.85*inch, rightMargin=0.85*inch,
                        topMargin=0.8*inch, bottomMargin=0.85*inch,
                        title="Single-gene spatial fields - methods",
                        author="rtAdvantage/spatialValidation")
doc.build(st, onFirstPage=footer, onLaterPages=footer)
print(f"wrote {OUT}")
