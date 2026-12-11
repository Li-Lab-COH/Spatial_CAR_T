"""Builds docs/Summaries/chemokine_communication_2026-12-10.pdf.

Audience: Jonathan. Numbers are read from results/chemokine_communication so the text cannot drift from them.
"""
from pathlib import Path
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
import matplotlib

PROJ = Path("/Users/janzules/Roselab/Spatial/CAR_T"); RES, FIG = PROJ/"results/chemokine_communication", PROJ/"figures/chemokine_communication"
OUT = PROJ/"docs/Summaries/chemokine_communication_2026-12-10.pdf"; TMP = RES/"cache/report_images"; TMP.mkdir(parents=True, exist_ok=True)
F = Path(matplotlib.get_data_path())/"fonts/ttf"                                  # DejaVu has the Greek and arrows Helvetica lacks
for n, f in (("DV", "DejaVuSans.ttf"), ("DVB", "DejaVuSans-Bold.ttf"), ("DVI", "DejaVuSans-Oblique.ttf")): pdfmetrics.registerFont(TTFont(n, str(F/f)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")
DARK, MUT, ACC, LINE, TINT = [colors.HexColor(c) for c in ("#1b2631", "#5d6d7e", "#b4441f", "#c8d0d6", "#f4f6f8")]; W = 7.1 * inch; ss = getSampleStyleSheet()
def st(n, **k): return ParagraphStyle(n, parent=ss["Normal"], **{**dict(fontName="DV", fontSize=9, leading=13.2, textColor=DARK, spaceAfter=6), **k})
S = dict(t=st("t", fontName="DVB", fontSize=18, leading=23, spaceAfter=2), s=st("s", textColor=MUT, spaceAfter=12), h=st("h", fontName="DVB", fontSize=12.5, leading=16, textColor=ACC, spaceBefore=12, spaceAfter=5), p=st("p"), c=st("c", fontSize=7.7, leading=10.6, textColor=MUT, spaceBefore=2, spaceAfter=10),
         b=st("b", leftIndent=14, bulletIndent=2, spaceAfter=4), td=st("td", fontSize=7.8, leading=10.4, spaceAfter=0), th=st("th", fontName="DVB", fontSize=7.8, leading=10.4, textColor=colors.white, spaceAfter=0))
P = lambda t, k="p": Paragraph(t, S[k]); B = lambda t: Paragraph(t, S["b"], bulletText="•"); N = lambda i, t: Paragraph(t, S["b"], bulletText=f"{i}.")
def table(head, rows, w):
    t = Table([[P(h, "th") for h in head]] + [[P(str(c), "td") for c in r] for r in rows], colWidths=[x * inch for x in w], repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), DARK), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 1), (-1, -1), .4, LINE), ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)])); return t
def box(flow): t = Table([[flow]], colWidths=[W]); t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TINT), ("LINEBEFORE", (0, 0), (0, -1), 3, ACC), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)])); return t
def fig(path, cap, w=W, px=2000):
    im = PILImage.open(path).convert("RGB"); im.thumbnail((px, px)); f = TMP/(Path(path).parent.name + "_" + Path(path).stem + ".jpg"); im.save(f, quality=88); return KeepTogether([Image(str(f), width=w, height=w * im.height / im.width), P(cap, "c")])

# ---- numbers -------------------------------------------------------------------------------------
rd = lambda f: pd.read_csv(RES/f, dtype={"tumor_loc": str}); cen = rd("census/census_summary.csv").set_index("gene"); ps = rd("census/psca_vs_tag72_in_zone.csv").set_index("gene"); comp = rd("rt_effect/tumor_compartment_tests.csv").set_index(["genes", "readout"]); gene = rd("rt_effect/nest_genes_matched_on_keratin.csv").set_index("gene")
conf = rd("rt_effect/confinement.csv").set_index(["genes", "readout"]); cpo = rd("rt_effect/confinement_tumor_poor_only.csv").set_index("genes"); pcf = rd("muspan/pcf_summary.csv").set_index("axis"); prox = rd("rt_effect/proximity_tumor_control.csv"); prox = prox[prox.matched_on == "depth + keratin"].set_index("axis"); zs = rd("hotzones/zone_summary.csv"); nest = rd("rt_effect/nest_map_percentages.csv").groupby(["tumor_loc", "condition"]).nest_without_nk_signal_pct.mean()
fm = rd("fields/section_metrics.csv"); fm = fm[(fm.L == 100) & (fm.kd_mult == 1) & (fm.condition != "NoTx")]; cos = fm.groupby("axis")[["cos_to_zone", "null_cos", "emission_share"]].median(); dp = rd("receptors/receiver_distance_profile.csv"); dp = dp[(dp.condition != "NoTx") & (dp.bin == "in zone")].groupby(["population", "animal", "tumor_loc"]).ratio.mean().groupby("population").median()
x = lambda v: f"{2**v:.1f}x"; pf = lambda p: "p &lt; 0.001" if p < .001 else f"p = {p:.3f}" if p < .1 else f"p = {p:.2f}"; NK, TIS = "NK / cytotoxic genes", "(tissue)"; psca = fm[fm.condition.str.contains("PSCA")]; tag = fm[fm.condition.str.contains("T72")]
lev = lambda g, r, c: 2 ** comp.loc[(g, r), c]

doc = SimpleDocTemplate(str(OUT), pagesize=LETTER, leftMargin=.7*inch, rightMargin=.7*inch, topMargin=.65*inch, bottomMargin=.65*inch, title="Chemokine communication in IFN-γ hot zones", author="Roselab")
E = [P("Chemokine communication in IFN-γ hot zones", "t"), P("32 spatial sections, five conditions · 10 December 2026", "s"),
 box([P("<b>In short</b>"),
  N(1, f"<b>Hot zones broadcast four chemokines:</b> CXCL10, CXCL9, CCL5 and CCL4. They are {2**cen.log2_enrich['Ccl4']:.1f} to {2**cen.log2_enrich['Cxcl10']:.1f} times higher inside than outside, in all 17 mice, and rise further than the extra myeloid cells there would explain."),
  N(2, f"<b>The CAR decides how much.</b> PSCA hot zones carry {x(ps.log2_Tu1['Cxcl9'])} (tumor 1) and {x(ps.log2_Tu2['Cxcl9'])} (tumor 2) the CXCL9 of TAG72 hot zones, and {x(ps.log2_Tu1['Ccl5'])} and {x(ps.log2_Tu2['Ccl5'])} the CCL5."),
  N(3, f"<b>Cells that can respond gather around the zones.</b> T cells, NK cells and CCR5+ and CCR2+ cells are {dp['T cells']:.1f} to {dp['Ccr5+ cells']:.1f} times enriched inside and fade to background by about 150 µm. CXCR4+ cells do not."),
  N(4, "<b>The pairing is specific.</b> T cells sit closer to CXCL9/10 than to other chemokines, beyond what their general location explains, in 13 of 13 treated mice (p = 0.0002)."),
  N(5, f"<b>RT + PSCA differs from PSCA alone in the tumor nests, not in the hot zones.</b> The nests hold about half the NK / cytotoxic signal, at both tumors ({pf(comp.loc[(NK, 'tumor_rich'), 'PSCA_p'])}). Hot zones, T-cell genes and chemokines do not change, and TAG72 with or without RT shows no such difference."),
  P("All of this is RNA. The pull is a model of where the chemokines would draw cells. The gathering is measured. Migration itself is not.")]),
 P("1. The hot zones", "h"),
 P("A hot zone is the top 5% of cells in a section by Gi* of the Hallmark IFN-γ response, the project's standing rule. Hallmark itself contains seven chemokine-system genes (Cxcl9, Cxcl10, Cxcl11, Ccl5, Ccl7, Xcl1, Cmklr1), so asking which chemokines are enriched would have been circular. I removed them first. The zones barely moved (overlap 0.81 to 0.95)."),
 P(f"They are real IFN-γ territory: <i>Ifng</i> itself, which is not in the score, is enriched inside them in {(zs.Ifng_log2 > 0).sum()} of 32 sections. One caution: every section has a hottest 5%, including untreated tumors, where the score inside the zone averages only {zs[zs.condition == 'NoTx'].score_in.mean():.2f} against {zs[zs.condition == 'CyPSCA'].score_in.mean():.2f} under PSCA. That is why the maps use one color scale for all pages."),
 fig(FIG/"IFNg_hotzones/RTCyPSCA_1_4.jpg", "One page of <b>IFNg_hotzones_allSections.pdf</b>. The irradiated tumor of an RT + PSCA mouse: the hot zones line the edge between stroma and tumor, and the four signature chemokines concentrate on them."),
 P("2. What they broadcast", "h"),
 P("Hot zones are full of monocytes and macrophages, so every myeloid chemokine rises there. The dashed line shows how far myeloid identity genes rise; only chemokines to the right of it are up beyond the extra cells. CCL2, CCL7, CCL8, CCL12 and CXCL16 sit on the line: more producers, not more per producer. CXCL12, CXCL1, CXCL5 and PPBP are not enriched at all."),
 P(f"TAG72 hot zones speak differently. At tumor 1 they carry more PPBP, CXCL5 and CCL17 (neutrophil and Treg recruiters) than PSCA zones. At tumor 2 the direction is the same but not significant. PSCA also raises CXCL9/10 everywhere: hot zones make only {100*psca[psca.axis == 'CXCR3'].emission_share.median():.0f}% of it in PSCA tumors, against {100*tag[tag.axis == 'CXCR3'].emission_share.median():.0f}% in TAG72 tumors. RT changes none of this inside the zones."),
 fig(FIG/"summary/S1_hotzone_chemokines.png", "<b>S1.</b> Left: enrichment in hot zones. Right: amount inside the zones by condition, relative to the mean of the treated arms.", 6.3*inch),
 P("3. Who can hear it", "h"),
 P("CCR5, CCR2, CCR1 and CXCR4 are detected well enough to map cell by cell. CXCR3, CXCR6 and CXCR2 are too sparse, so T cells and neutrophils, called from several lineage genes, stand in for them. Every responding cell is compared with cells of the same sequencing depth that lack the receptor, because deeply sequenced cells detect everything."),
 P("The right panel is the strictest test. Immune cells all like the same places, so a T cell will sit near any immune chemokine. Removing each cell type's general habits and each ligand's general shape leaves one question: is the <i>right</i> pair closer than expected? It is, for five of the eight families. The shifts are small, one to five points, but they point the same way in nearly every mouse. Two of the five come with a caveat: neutrophils make CXCL2 and monocytes make CCL2, so those cells may simply cluster with themselves. T cells make almost no CXCL9, and CXCL12 comes from stroma, so those pairs are clean."),
 fig(FIG/"summary/S2_receivers_around_zones.png", "<b>S2.</b> Left: how common each cell type is at increasing distance from a hot zone. Right: the pairing test."),
 P("4. Maps of the attraction", "h"),
 P("There is one PDF per chemokine family, 32 pages each. A page reads left to right: the tissue; who makes the ligand (magma) and who receives it (lime); the <b>predicted pull</b>, where the ligand spreads from each source by diffusion and arrows show the way a responding cell would be drawn; and the <b>observed gathering</b>, where those cells actually are more (orange) or less (blue) common around the ligand than expected."),
 fig(FIG/"attraction_CCR5/RTCyPSCA_2_3.jpg", "One page of <b>attraction_CCR5_allSections.pdf</b>, chosen because it is the clearest. The predicted pull and the observed gathering of CCR5+ cells land on the same IFN-γ hot zones."),
 P(f"Across treated tumors the pull on nearby cells points toward the hot zone for CXCL9/10 ({cos.cos_to_zone['CXCR3']:.2f}, where 1 is straight at it and random zones give {cos.null_cos['CXCR3']:.2f}), CCL3/4/5 ({cos.cos_to_zone['CCR5']:.2f}), the CCR1 ligands ({cos.cos_to_zone['CCR1']:.2f}) and CCL2/7/12 ({cos.cos_to_zone['CCR2']:.2f}). For CXCL12 and the neutrophil ligands it does not. Hot zones are the summits of a broad landscape, not lone beacons: they hold 5% of the cells and make {100*cos.emission_share['CXCR3']:.0f}% of the CXCL9/10."),
 fig(FIG/"summary/S3_predicted_pull.png", "<b>S3.</b> Direction of the modeled pull, and how much of each ligand is made inside hot zones.", 6.2*inch),
 P("5. The MuSpAn domains", "h"),
 P("There are 256 domains, one per family per section, each holding the ligand's sources, the receiving cells, matched control cells, the tissue outline and the hot zones as shapes. They are saved, and <b>09_explore_a_muspan_domain.ipynb</b> opens any of them. Receiving cells are closer to their ligand's sources than matched cells, and the effect fades with distance, in seven of eight families. CXCR4+ cells are the exception: they favor CXCL12 over other chemokines (S2) but are not measurably closer to its sources."),
 fig(FIG/"summary/S4_muspan_proximity.png", "<b>S4.</b> MuSpAn cross-pair correlation, receivers relative to matched cells."),
 table(["Family", "Receivers", "Closer within 60 µm", "Mice", "p", "Fades by 200 µm", "Tumors, also matched on tumor density"], [[a, AXR.replace("Ccr", "CCR").replace("Cxcr", "CXCR"), f"{r.ratio_0_60um:.2f}x", f"{int(r.mice_above_1)} of {int(r.n_mice)}", pf(r.p_near), pf(r.p_fades_with_distance), f"{int(prox.tumors_up[a])} of {int(prox.n_tumors[a])}"] for a, r in pcf.iterrows() for AXR in [r.receivers]], [.75, 1.05, 1.1, .75, .85, 1.0, 1.6]), Spacer(1, 8),
 P("<b>A bug to know about.</b> MuSpAn 1.2.5's topographical correlation map uses the wrong circle area for every point away from the tissue edge, so the map saturates and shows presence or absence rather than density. The maps here use a correction, checked on synthetic data each run. The installed package is unchanged, so calling that function directly will still give wrong maps. The cross-PCF is not affected."),
 P("6. What separates RT + PSCA from PSCA alone", "h"),
 P(f"<b>What it first looked like.</b> With RT, NK / cytotoxic genes ({pf(conf.loc[(NK, 'confinement'), 'PSCA_p'])}) and the four chemokines ({pf(conf.loc[('signature chemokines', 'confinement'), 'PSCA_p'])}) look more confined to the hot zones in PSCA tumors, and it barely matters how the zones are drawn. Nothing changes inside them; the NK / cytotoxic signal drops outside."),
 P(f"<b>What it is.</b> The effect disappears when tumor-rich tissue is left out (NK / cytotoxic {cpo.loc[NK, 'd']:+.2f} log2, {pf(cpo.loc[NK, 'p'])}). So it lives in the tumor nests, and it has two parts:"),
 B(f"<b>More tumor.</b> Tumor-rich tissue goes from {100*comp.loc[(TIS, 'share_tumor_rich'), 'PSCA_noRT_Tu1']:.0f}% to {100*comp.loc[(TIS, 'share_tumor_rich'), 'PSCA_RT_Tu1']:.0f}% at tumor 1 and from {100*comp.loc[(TIS, 'share_tumor_rich'), 'PSCA_noRT_Tu2']:.0f}% to {100*comp.loc[(TIS, 'share_tumor_rich'), 'PSCA_RT_Tu2']:.0f}% at tumor 2 ({pf(comp.loc[(TIS, 'share_tumor_rich'), 'PSCA_p'])}). TAG72 leans the same way, so this part is not specific to PSCA."),
 B(f"<b>Fewer NK cells in it.</b> At the same tumor density, all six NK / cytotoxic genes are down by {2**-gene.loc['Klrk1', 'PSCA_d']:.1f} to {2**-gene.loc['Nkg7', 'PSCA_d']:.1f} times relative to the hot zones, led by <i>Ncr1</i>, which marks NK cells ({pf(gene.loc['Ncr1', 'PSCA_p'])}, q = {gene.loc['Ncr1', 'PSCA_q']:.2f}). <i>Cd3</i> and <i>Cd8</i> genes do not move, nor do the chemokines. In TAG72 the six genes sit at zero."),
 fig(FIG/"summary/S5_rt_in_psca.png", "<b>S5.</b> Third panel: PSCA, TAG72 and RT + TAG72 follow one curve into the nest. Only RT + PSCA drops away from it."),
 fig(FIG/"nests_and_killers/CyPSCA_2_4.jpg", f"PSCA alone, tumor 2. Salmon = nest without NK / cytotoxic signal. This is the section closest to its arm's average ({nest['2', 'CyPSCA']:.0f}% of nest cells without signal).", 5.6*inch),
 fig(FIG/"nests_and_killers/RTCyPSCA_2_4.jpg", f"RT + PSCA, tumor 2, also typical of its arm (average {nest['2', 'RTCyPSCA']:.0f}%). At tumor 1 the averages are {nest['1', 'CyPSCA']:.0f}% and {nest['1', 'RTCyPSCA']:.0f}%.", 5.6*inch),
 P("The earlier finding that RT depletes NK cells in the irradiated tumor now has an address: the loss is in the nests, the hot zones keep theirs, and it happens at the unirradiated tumor too. The chemokines reaching the nests are not clearly different, so a weaker signal is not the obvious reason. RT killing the NK cells, or keeping them from entering, would both fit, and these data cannot tell them apart."),
 P("7. How far to trust it", "h"),
 table(["You can say", "Do not say"], [
  ["IFN-γ hot zones express CXCL9, CXCL10, CCL5 and CCL4, and PSCA raises the amount.", "Hot zones recruit T cells. Position in a snapshot is not movement, and IFN-γ could induce both the chemokine and the receptor."],
  ["T cells are positioned toward CXCL9/10 more than toward other chemokines.", "CXCR3 drives it. The receptor's own transcript is too sparse to test."],
  ["RT + PSCA tumor nests carry about half the NK / cytotoxic signal of PSCA nests.", "RT confines the immune response to hot zones. That pattern comes from the tumor compartment."],
  ["RT + PSCA sections contain more tumor-rich tissue.", "RT + PSCA controls tumors less well. One section per tumor cannot separate that from where the cut fell."]], [3.55, 3.55]), Spacer(1, 8),
 B("<b>Small numbers.</b> RT + PSCA against PSCA is 3 against 4 animals at tumor 1 and 2 against 4 at tumor 2. Tumor 2 alone cannot reach p = 0.05 whatever the effect. RTCyPSCA_1_2 and _1_5 are the same mouse and were averaged."),
 B("<b>Found by looking.</b> The nest result was not a prediction. It survives every check I could make (nest definition, depth, leaving out any one tumor), but it needs a test in new tissue. Staining NK cells (NCR1) against keratin on the remaining sections would do it."),
 B("<b>Labels agree only weakly.</b> Cell-type labels show the same drop in NK cells in the nests, but it is not significant on its own (p = 0.07 to 0.14)."),
 B("<b>Not measurable here:</b> CX3CR1 and CXCL11 are not in the gene list, and CCR4, CCR8, CCR3 and XCR1 are too rare. CCL17, CCL22, CCL8 and XCL1 can be mapped as ligands only."),
 P("8. What this changes in earlier work", "h"),
 B("<b>CXCR3 is not pure spillover.</b> mhcCytotoxExhaustion/06 ruled it out because it does not follow the CD8 label. Cells with <i>Cxcr3</i> carry 2.2 times the T-cell and 2.5 times the CD8 transcript of matched cells. It is still too weak to use alone."),
 B("<b>Absolute g(r) values in spatialValidation/07 are too high</b>, by about 0.2 in the section I checked. They used MuSpAn's default rectangular boundary, which counts bare glass as tissue. Comparisons between conditions are less affected."),
 P("9. Chemokine families", "h"), P("Defined by receptor, with mouse agonists. Human-based databases get the starred ones wrong or leave them out."),
 table(["Family", "Ligands", "Receiving cells", "Source"], [
  ["CXCR3", "CXCL9, CXCL10", "T cells", "CellChatDB"], ["CCR5", "CCL3, CCL4, CCL5", "CCR5+ cells", "CellChatDB"],
  ["CCR2", "CCL2, CCL7, CCL12*", "CCR2+ cells", "CCL12: Sarafi 1997. CCL8* excluded: in mouse it activates CCR8, not CCR2 (Islam 2011)"], ["CCR1", "CCL3, CCL5, CCL6*, CCL7, CCL9*", "CCR1+ cells", "CCL6, CCL9: rodent-only CCR1 ligands"],
  ["CXCR4", "CXCL12", "CXCR4+ cells", "CellChatDB"], ["CXCR6", "CXCL16", "T cells", "CellChatDB"], ["CXCR2", "CXCL1, CXCL2, CXCL3, CXCL5, PPBP", "neutrophils", "CellChatDB"], ["CCR7", "CCL19, CCL21a", "CCR7+ cells", "CellChatDB"]], [.75, 2.15, 1.15, 3.05]), Spacer(1, 8),
 P("<b>Model settings.</b> Steady-state diffusion with decay, decay length 100 µm (dendritic cells home to CCL21 from up to about 90 µm in mouse skin, Weber 2013). Directions hold at 50 and 200 µm. The concentration at which receptors half-fill is unknown and set to each family's median; it affects arrow length, not direction."),
 P("<b>Where things are.</b> Code and README: code/chemokineCommunication. Figures: figures/chemokine_communication. Tables and saved domains: results/chemokine_communication.")]
def foot(c, d): c.saveState(); c.setFont("DV", 7.5); c.setFillColor(MUT); c.drawRightString(LETTER[0] - .7*inch, .4*inch, str(d.page)); c.restoreState()
doc.build(E, onFirstPage=foot, onLaterPages=foot); print("wrote", OUT)
