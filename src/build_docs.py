"""Write docs/EduPredict_Report.docx and docs/EduPredict_Slides.pptx from outputs/summary.json."""
import json
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pptx import Presentation
from pptx.dml.color import RGBColor as C
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Emu, Inches, Pt as P
from PIL import Image, ImageChops

R = Path(__file__).resolve().parent.parent; F = R / "outputs/figures"; S = json.loads((R / "outputs/summary.json").read_text())
for f in F.glob("08_force_*.png"):  # SHAP leaves a wide empty margin under force plots
    im = Image.open(f).convert("RGB"); box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox(); im.crop(box).save(f)
cmp = {(r["scenario"], r["model"]): r for r in S["comparison"]}; al = {r["scenario"]: r for r in S["alert"]}; q, r1 = S["quality"], S["rq1"]
raw = [x for x in S["rq2"] if x["p_value"] < .05]; bonf = [x for x in S["rq2"] if x["p_value"] < .05 / len(S["rq2"])]
top = {s: list(S["importance"][s])[:5] for s in "AB"}; bestA, bestB = S["best"]["A"], S["best"]["B"]
testbest = {s: max((r for r in S["comparison"] if r["scenario"] == s), key=lambda r: r["f1"]) for s in "AB"}
METRO = {"f1": "F1", "roc_auc": "ROC-AUC"}; MEMBERS = "Aamna Qureshi (FA23-BCS-002) and Hira Khurshid (FA23-BCS-038)"
RAW = "; ".join(f"{x['ensemble']} in scenario {x['scenario']} on {METRO[x['metric']]} (+{x['gain_over_LR']:.3f}, p = {x['p_value']:.3f})" for x in raw)

# ---------- report ----------
d = Document(); sec = d.sections[0]; sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.3); sec.top_margin = sec.bottom_margin = Cm(2.2)
st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11); st.paragraph_format.space_after = Pt(7); st.paragraph_format.line_spacing = 1.12
for n, z in (("Title", 26), ("Heading 1", 17), ("Heading 2", 13)):
    h = d.styles[n]; h.font.name = "Calibri"; h.font.size = Pt(z); h.font.color.rgb = RGBColor(0, 0x46, 0x3C); h.font.bold = True
    f = h.element.get_or_add_rPr().find(qn("w:rFonts")); [f.attrib.pop(qn(f"w:{a}"), None) for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme")]; f.set(qn("w:hAnsi"), "Calibri")
def p(t, style=None):
    x = d.add_paragraph(style=style)
    for i, part in enumerate(t.split("**")): x.add_run(part).bold = bool(i % 2)
    return x
fig = [0]; tab = [0]
def pic(name, cap, w=16):
    fig[0] += 1; d.add_picture(str(F / f"{name}.png"), width=Cm(w)); d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER; d.paragraphs[-1].paragraph_format.keep_with_next = True
    c = d.add_paragraph(f"Figure {fig[0]}. {cap}", style="Caption"); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
def table(cap, head, rows):
    tab[0] += 1; c = d.add_paragraph(f"Table {tab[0]}. {cap}", style="Caption"); c.paragraph_format.keep_with_next = True
    t = d.add_table(1, len(head), style="Light Grid Accent 1" if False else "Table Grid")
    for i, h in enumerate(head):
        t.rows[0].cells[i].text = ""; run = t.rows[0].cells[i].paragraphs[0].add_run(h); run.bold = True; run.font.size = Pt(9.5); run.font.color.rgb = RGBColor(255, 255, 255)
        sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "00463C"); t.rows[0].cells[i]._tc.get_or_add_tcPr().append(sh)
    th = OxmlElement("w:tblHeader"); t.rows[0]._tr.get_or_add_trPr().append(th)
    for r in rows:
        cs = t.add_row().cells; cant = OxmlElement("w:cantSplit"); t.rows[-1]._tr.get_or_add_trPr().append(cant)
        for i, v in enumerate(r): cs[i].text = ""; cs[i].paragraphs[0].add_run(str(v)).font.size = Pt(9.5)
    for row in t.rows:
        for c in row.cells: c.paragraphs[0].paragraph_format.space_after = Pt(2)
    d.add_paragraph().paragraph_format.space_after = Pt(2)
d.styles["Caption"].font.size = Pt(9.5); d.styles["Caption"].font.color.rgb = RGBColor(0x50, 0x62, 0x5D)

d.add_paragraph("EduPredict: An Explainable Machine Learning Framework for Early Identification of Academically At-Risk Students", style="Title")
p(f"Final technical report. Course: Data Science. Submitted to: Sir Fiaz Gul.\nGroup members: {MEMBERS}.")
d.add_heading("Abstract", 1)
p(f"EduPredict predicts whether a secondary school student will fail (final grade below 10 of 20) and explains each prediction. We trained Logistic Regression, Random Forest and XGBoost on the UCI Student Performance dataset (649 students, 33 attributes) in two scenarios: with the period grades G1 and G2 (A) and without them (B). On 130 held-out students, the start-of-term model caught **{al['B']['tp']} of {al['B']['tp']+al['B']['fn']}** at-risk students with {al['B']['fp']} false alarms, and the model with grades caught **{al['A']['tp']} of {al['A']['tp']+al['A']['fn']}** with {al['A']['fp']}. SHAP shows that period grades dominate when present; without them, school and past failures matter most. The ensembles did not clearly beat the linear baseline. The selected models also run offline in a phone app.")
d.add_heading("1. Introduction", 1)
p("Academic failure is usually noticed after the final exam, when it is too late to help. The aim of this project is to learn a mapping from pre-examination attributes to Pass or At-Risk, while showing why each prediction was made. We ask three questions:")
for t in ("**RQ1.** To what extent can non-academic attributes predict academic failure?", "**RQ2.** Do ensemble methods significantly outperform a linear baseline on this dataset?", "**RQ3.** Which features carry the highest Shapley value contribution to the at-risk prediction?"): p(t, "List Bullet")
d.add_heading("2. Data", 1)
p(f"The data is the Portuguese-course file (student-por.csv) of the UCI Student Performance dataset, collected at two Portuguese secondary schools (Cortez and Silva, 2008). It has {q['rows']} rows, {q['missing']} missing values and {q['duplicates']} duplicate rows. The target is At-Risk when G3 is below 10: **{q['at_risk']} students ({q['at_risk_rate']:.1%})**, so the classes are imbalanced. {q['G3_zero']} students have a final grade of 0; these records were kept. The full data dictionary is in outputs/data_dictionary.csv.")
pic("01_target", "Final grade distribution and class balance.")
d.add_heading("3. Exploratory analysis", 1)
p("The at-risk rate rises steeply with past failures, and is far higher among students who do not plan higher education. It falls as weekly study time increases. It also differs strongly between the two schools.")
pic("03_risk_by_attribute", "At-risk rate by attribute, with group sizes. Some groups are small.")
p("G1 and G2 are strongly correlated with G3. A model that uses them is accurate but late, which is why scenario B leaves them out.")
pic("04_absences_leakage", "Absences by outcome, and the relationship between G2 and G3.", 14.5); pic("02_correlation", "Spearman correlation of the numeric attributes.", 13)
d.add_heading("4. Method", 1)
for t in ("**Features.** Numeric and ordinal attributes were standardised, two-level attributes mapped to 0/1, and nominal attributes one-hot encoded. All encoders were fitted inside each training fold.",
          "**Split.** 80/20 stratified: 519 training and 130 test students (20 at risk).", "**Tuning.** GridSearchCV with 5-fold stratified cross-validation, refitted on F1.",
          "**Imbalance.** The grid chose between class weights and SMOTE for each model. SMOTE was a pipeline step, so it only touched training folds.",
          "**Model choice.** The model with the best cross-validated F1 in each scenario was selected.",
          f"**Alert threshold.** Missing an at-risk student costs more than a false alarm, so the threshold maximises F2 on out-of-fold training predictions. This gave {al['A']['threshold']} in scenario A and {al['B']['threshold']} in scenario B. These low values reflect how the models scale their scores, which are not calibrated probabilities.",
          "**Test set.** It was not used for any choice of model, hyperparameter or threshold. During development the pipeline was re-run after the threshold search range was widened; that range concerns training data only."): p(t, "List Bullet")
d.add_heading("5. Results", 1); d.add_heading("5.1 Model comparison", 2)
table("All models in both scenarios. CV is the mean ± standard deviation over 5 folds; test columns use the standard 0.5 cut-off.", ["Sc.", "Model", "Imbalance", "CV F1", "CV recall", "CV AUC", "Test prec.", "Test recall", "Test F1", "Test AUC"],
      [[r["scenario"], r["model"], r["imbalance"], f"{r['cv_f1']:.2f} ± {r['cv_f1_sd']:.2f}", f"{r['cv_recall']:.2f} ± {r['cv_recall_sd']:.2f}", f"{r['cv_roc_auc']:.2f} ± {r['cv_roc_auc_sd']:.2f}", f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['f1']:.2f}", f"{r['roc_auc']:.2f}"] for r in S["comparison"]])
p(f"Cross-validation selected **{bestA}** for scenario A and **{bestB}** for scenario B. On the test set the order changed: {testbest['A']['model']} had the best F1 in scenario A ({testbest['A']['f1']:.2f}) and {testbest['B']['model']} in scenario B ({testbest['B']['f1']:.2f}). With only 20 at-risk test students, one student moves recall by 5 points, so these differences are within noise. We kept the cross-validated choice, because picking a model by its test score would bias the evaluation.")
pic("05_roc_pr", "ROC and precision-recall curves on the test set.", 14.5)
d.add_heading("5.2 Performance at the alert threshold", 2)
table("Selected models on the test set at the alert threshold.", ["Scenario", "Model", "Threshold", "Recall", "Precision", "F1", "Caught", "Missed", "False alarms"], [[s, al[s]["model"], al[s]["threshold"], f"{al[s]['recall']:.2f}", f"{al[s]['precision']:.2f}", f"{al[s]['f1']:.2f}", al[s]["tp"], al[s]["fn"], al[s]["fp"]] for s in "AB"])
pic("06_confusion", "Confusion matrices at the alert threshold.", 12.5)
p(f"The price of earliness is precision. In scenario B about {al['B']['fp']/(al['B']['fp']+al['B']['tp']):.0%} of alerts are false, compared with {al['A']['fp']/(al['A']['fp']+al['A']['tp']):.0%} in scenario A. That suits a low-cost first step such as a conversation, not a serious measure.")
d.add_heading("5.3 Explainability", 2)
p("One-hot columns that belong to the same attribute were summed, giving one SHAP value per attribute. Scenario A is in log-odds and scenario B in score units, so sizes should not be compared across the two plots.")
pic("07_shap_summary_A", "SHAP summary, scenario A.", 12.5); pic("07_shap_summary_B", "SHAP summary, scenario B.", 12.5)
pic("08_force_B_highest_risk", "Force plot for the highest-risk test student, scenario B."); pic("08_force_B_lowest_risk", "Force plot for the lowest-risk test student, scenario B.")
d.add_heading("6. Answers to the research questions", 1)
p(f"**RQ1: partly.** Without any grades, the repeated cross-validation ROC-AUC is {r1['B_auc']:.2f}. Removing past failures as well, which is the last attribute that records academic history, lowers it to {r1['B_no_failures_auc']:.2f}. That is well above chance (0.50), but F1 falls from {r1['B_f1']:.2f} to {r1['B_no_failures_f1']:.2f}.")
p(f"**RQ2: not clearly.** We compared each ensemble with Logistic Regression over 50 cross-validation splits using the Nadeau-Bengio corrected t-test. {len(raw)} of {len(S['rq2'])} comparisons reached p < 0.05" + (f": {RAW}. " if raw else ". ") + (f"{len(bonf)} remained" if bonf else "None remained") + " significant after Bonferroni correction.")
p(f"**RQ3.** In scenario A the largest mean absolute SHAP values belong to {', '.join(top['A'])}. In scenario B they belong to {', '.join(top['B'])}. SHAP describes what the model uses, not what causes failure.")
d.add_heading("7. Phone app", 1)
p("The selected models were exported to a phone app that works offline. It scores a student as details are entered, shows the SHAP reasons, suggests points to discuss, and keeps a list sorted by risk. The app re-implements the trees and exact TreeSHAP in JavaScript; on all 130 test students its scores and SHAP values match Python to within 0.001 (src/test_app.js). The app shows a risk index in which 50 is the alert threshold.")
d.add_heading("8. Limitations and ethics", 1)
for t in ("The dataset is small and comes from two schools in one country, so the models may not hold elsewhere without retraining.", "School is a strong predictor. It stands for unmeasured differences and would mean nothing at a new school.", "Attributes such as sex and parents' jobs can encode social disadvantage. Predictions should prompt support, never penalties.", "Scores are not calibrated probabilities.", "Repeated cross-validation reuses hyperparameters tuned on the same training data, so its scores are slightly optimistic for all models."): p(t, "List Bullet")
d.add_heading("9. Conclusion", 1)
p("Useful early warnings are possible before any grade exists, at the cost of many false alarms; adding period grades makes them more precise. On a dataset of this size, a simple linear model remains a serious competitor to ensembles. Next steps are calibration, a fairness check by group, and testing on local data.")
d.add_heading("References", 1)
for t in ("Cortez, P., & Silva, A. (2008). Using Data Mining to Predict Secondary School Student Performance. Proceedings of the 5th Future Business Technology Conference, Porto, Portugal.", "Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems 30.", "Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD Conference.", "Chawla, N. V., et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. Journal of Artificial Intelligence Research, 16, 321–357.", "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.", "Nadeau, C., & Bengio, Y. (2003). Inference for the Generalization Error. Machine Learning, 52, 239–281."): p(t, "List Number")
d.save(R / "docs/EduPredict_Report.docx")

# ---------- slides ----------
G, L, K, INK, SOFT = C(0, 0x46, 0x3C), C(0xE6, 0xF5, 0xC8), C(0xFF, 0x6F, 0x59), C(0x10, 0x20, 0x1C), C(0x50, 0x62, 0x5D)
pr = Presentation(); pr.slide_width, pr.slide_height = Inches(13.333), Inches(7.5)
def slide(title, dark=False, size=32):
    s = pr.slides.add_slide(pr.slide_layouts[5]); t = s.shapes.title; t.left, t.top, t.width, t.height = Inches(.7), Inches(.45), Inches(11.9), Inches(1.2)
    t.text_frame.word_wrap = True; t.text_frame.text = title; q_ = t.text_frame.paragraphs[0]; q_.alignment = 1; f = q_.runs[0].font; f.size, f.bold, f.name = P(size), True, "Calibri"; f.color.rgb = L if dark else G
    if dark: s.background.fill.solid(); s.background.fill.fore_color.rgb = G
    return s
def text(s, items, x, y, w, h, size=20, color=INK):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame; tf.word_wrap = True
    for i, t in enumerate(items):
        a = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); a.space_after = P(10)
        for j, part in enumerate(t.split("**")):
            if part: r = a.add_run(); r.text = part; r.font.size, r.font.name, r.font.bold = P(size), "Calibri", bool(j % 2); r.font.color.rgb = color
def image(s, name, x, y, w, h):
    iw, ih = Image.open(F / f"{name}.png").size; k = min(w / iw, h / ih); s.shapes.add_picture(str(F / f"{name}.png"), Inches(x + (w - iw * k) / 2), Inches(y + (h - ih * k) / 2), Inches(iw * k))
s = slide("EduPredict: spotting at-risk students early, and showing why", True, 44); s.shapes.title.top, s.shapes.title.height = Inches(1.7), Inches(2)
text(s, ["Data Science course project, submitted to Sir Fiaz Gul", MEMBERS], .7, 4.3, 11.5, 1.5, 22, L)
s = slide("Failure is usually noticed after the final exam, when help comes too late")
text(s, ["**Goal.** Predict Pass or At-Risk (final grade below 10 of 20) from what a school already knows, and explain each prediction.", "**RQ1.** How well do non-academic attributes predict failure?", "**RQ2.** Do ensembles beat a linear baseline?", "**RQ3.** Which attributes drive the prediction?"], .7, 1.9, 11.5, 5, 24)
s = slide(f"Only {q['at_risk']} of {q['rows']} students are at risk, so accuracy alone misleads"); image(s, "01_target", .7, 1.75, 11.9, 4.4); text(s, ["UCI Student Performance, Portuguese course: 33 attributes, no missing values, no duplicates."], .7, 6.4, 11.9, .8, 18, SOFT)
s = slide("Past failures, low ambition and little study time go with higher risk"); image(s, "03_risk_by_attribute", .7, 1.6, 11.9, 5.5)
s = slide("Two scenarios separate accuracy from earliness")
for i, (h, b) in enumerate((("A: with G1 and G2", ["Uses both period grades.", "More precise, but the term is already well under way."]), ("B: without grades", ["Uses only background and behaviour.", "Works from the first week of term."]))):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(.7 + i * 6.1), Inches(1.8), Inches(5.8), Inches(2.3)); r.fill.solid(); r.fill.fore_color.rgb = G if i else L; r.line.fill.background(); text(s, [f"**{h}**"] + b, .95 + i * 6.1, 1.95, 5.3, 2, 20, L if i else G)
text(s, ["**Models.** Logistic Regression, Random Forest, XGBoost.", "**Tuning.** GridSearchCV, 5-fold stratified, choosing class weights or SMOTE inside the training folds.", "**Alerts.** The threshold favours recall (F2) and is set on training data. The 20% test set takes no part in any choice."], .7, 4.4, 11.9, 2.8, 20)
s = slide("Ensembles lead in cross-validation, but the test set does not confirm it")
rows = S["comparison"]; t = s.shapes.add_table(len(rows) + 1, 6, Inches(.7), Inches(1.8), Inches(11.9), Inches(3.7)).table
for i, w in enumerate((1.4, 3.7, 1.9, 1.5, 1.6, 1.8)): t.columns[i].width = Inches(w)
for i, r in enumerate([["Scenario", "Model", "CV F1", "Test F1", "Test recall", "Test ROC-AUC"]] + [[r["scenario"], r["model"] + (" (selected)" if S["best"][r["scenario"]] == r["model"] else ""), f"{r['cv_f1']:.2f} ± {r['cv_f1_sd']:.2f}", f"{r['f1']:.2f}", f"{r['recall']:.2f}", f"{r['roc_auc']:.2f}"] for r in rows]):
    for j, v in enumerate(r):
        c = t.cell(i, j); c.text = v; c.fill.solid(); c.fill.fore_color.rgb = G if i == 0 else C(255, 255, 255) if i < 4 else C(0xF1, 0xF7, 0xF3); fo = c.text_frame.paragraphs[0].runs[0].font; fo.size, fo.name = P(17), "Calibri"; fo.bold = i == 0 or "(selected)" in r[1]; fo.color.rgb = L if i == 0 else INK
text(s, [f"{len(raw)} of {len(S['rq2'])} ensemble-versus-baseline tests reach p < 0.05; {len(bonf) or 'none'} survive correction for multiple tests. Test metrics use the 0.5 cut-off and only 20 at-risk students."], .7, 5.9, 11.9, 1.2, 18, SOFT)
s = slide(f"Before any grade exists, it catches {al['B']['tp']} of {al['B']['tp']+al['B']['fn']} at-risk students"); image(s, "06_confusion", .7, 1.7, 7.4, 4.6)
text(s, [f"**Start of term (B).** Recall {al['B']['recall']:.0%}, precision {al['B']['precision']:.0%}: {al['B']['fp']} false alarms.", f"**With grades (A).** Recall {al['A']['recall']:.0%}, precision {al['A']['precision']:.0%}: {al['A']['fp']} false alarms.", "Good enough to decide whom to talk to first, not to judge a student."], 8.4, 2, 4.3, 4.5, 20)
s = slide("With grades, G2 and G1 dominate. Without them, school and past failures lead"); image(s, "07_shap_summary_A", .5, 1.7, 6.1, 5.3); image(s, "07_shap_summary_B", 6.7, 1.7, 6.1, 5.3)
s = slide("Each prediction can be explained student by student"); image(s, "08_force_B_highest_risk", .7, 1.7, 11.9, 2.6); image(s, "08_force_B_lowest_risk", .7, 4.4, 11.9, 2.6)
s = slide("The models run offline in a phone app"); text(s, ["**Check.** Enter details and see the risk index and reasons change live.", "**Students.** Keep a list, highest risk first.", "**Results.** Test performance, model comparison and research answers.", "**Verified.** Scores and SHAP values match Python on all 130 test students."], .7, 1.9, 11.5, 4.8, 24)
s = slide("Early warning works, with limits", True)
text(s, [f"**RQ1.** Partly: ROC-AUC {r1['B_auc']:.2f} without grades, {r1['B_no_failures_auc']:.2f} without past failures too.", "**RQ2.** Not clearly: the linear baseline stays competitive.", f"**RQ3.** {top['A'][0]} and {top['A'][1]} with grades; {top['B'][0]} and {top['B'][1]} without.", "**Limits.** 649 students, two Portuguese schools, uncalibrated scores.", "**Next.** Calibration, a fairness check by group, and local data."], .7, 1.9, 11.7, 5, 24, L)
pr.save(R / "docs/EduPredict_Slides.pptx"); print("docs written")
