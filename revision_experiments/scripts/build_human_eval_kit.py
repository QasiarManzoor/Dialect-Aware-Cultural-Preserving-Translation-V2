"""Build the blinded human-evaluation kit (200 stratified items, 3 annotator sheets, key).

Usage: python build_human_eval_kit.py <DACTS repo dir> <outputs.pkl from reproduce_and_full_pipeline.py> <output dir>
"""
import pickle, random, sys
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
sys.path.insert(0, sys.argv[1] + "/src")
from dacts.framework import CULTURAL_MARKERS
O = pickle.load(open(sys.argv[2], "rb")); OUT = sys.argv[3]
rng = random.Random(42); D = ["egy", "glf", "lev", "mgr"]; NAME = {"egy": "Egyptian", "glf": "Gulf", "lev": "Levantine", "mgr": "Maghrebi"}
items = []
for d in D:
    o = O[d]; n = len(o["src"])
    ok = [i for i in range(n) if o["src"][i].strip() and o["reported"][i].strip()]
    mk = [i for i in ok if any(w in CULTURAL_MARKERS for w in o["src"][i].split())]
    rest = [i for i in ok if i not in set(mk)]
    pick = rng.sample(mk, 15) + rng.sample(rest, 35)
    for i in pick:
        items.append(dict(d=d, i=i, marker=i in set(mk), raw=o["raw"][i], ref=o["refs"][0][i], dacts=o["reported"][i], copy=o["copy"][i]))
rng.shuffle(items)
F = "Arial"; H = Font(name=F, bold=True, color="FFFFFF"); HF = PatternFill("solid", fgColor="1F4E79"); IN = PatternFill("solid", fgColor="FFF2CC")
thin = Side(style="thin", color="BFBFBF"); B = Border(left=thin, right=thin, top=thin, bottom=thin)
def sheet_instr(ws):
    ws.title = "Instructions"
    lines = [("Human evaluation of DA-to-MSA normalisation", True), ("", False),
        ("Each row shows a dialectal Arabic tweet, one human MSA reference, and two system outputs (A and B) in random order. The outputs are written without hamza and diacritics because both systems work on orthographically normalised text; do not penalise this.", False), ("", False),
        ("What to fill in: only the yellow cells in the 'Annotation' sheet. Use the drop-down lists.", True),
        ("Adequacy (1-5): how much of the meaning of the SOURCE tweet the output conveys. 5 = all meaning; 4 = most; 3 = much; 2 = little; 1 = none or wrong meaning.", False),
        ("Fluency (1-5): how well-formed the output is as Modern Standard Arabic, ignoring meaning. 5 = flawless MSA; 4 = good MSA with minor slips; 3 = understandable but mixed dialect/MSA; 2 = largely dialectal or broken; 1 = incomprehensible.", False),
        ("Markers preserved (Yes / No / N/A): are all religious formulae, honorifics and sacred names in the source kept with the same meaning in the output? Choose N/A if the source contains none.", False),
        ("Comment (optional): anything notable, e.g. a wrongly changed name or a meaning reversal.", False), ("", False),
        ("Use the reference only as a guide: a correct output may be worded differently from it.", False),
        ("Judge each output on its own; A and B may both be good or both poor.", False),
        ("Work in sessions of at most one hour. Expected time: about 30-40 seconds per row (2-3 hours in total).", False), ("", False),
        ("Example of a completed row (illustrative only):", True),
        ("Output A: Adequacy 4, Fluency 4, Markers N/A.   Output B: Adequacy 4, Fluency 2, Markers N/A.   Comment: B keeps the dialectal verb.", False)]
    for r, (t, b) in enumerate(lines, 1):
        c = ws.cell(r, 1, t); c.font = Font(name=F, bold=b, size=12 if r == 1 else 11); c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 120
def ann(path, annot):
    wb = Workbook(); sheet_instr(wb.active); ws = wb.create_sheet("Annotation")
    cols = ["Item", "Dialect", "Source tweet", "Reference (MSA)", "Output A", "Adequacy A", "Fluency A", "Markers A", "Output B", "Adequacy B", "Fluency B", "Markers B", "Comment"]
    widths = [7, 10, 45, 45, 45, 10, 10, 10, 45, 10, 10, 10, 30]
    for j, (c, w) in enumerate(zip(cols, widths), 1):
        x = ws.cell(1, j, c); x.font = H; x.fill = HF; x.alignment = Alignment(wrap_text=True, horizontal="center"); ws.column_dimensions[x.column_letter].width = w
    v15 = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True); vm = DataValidation(type="list", formula1='"Yes,No,N/A"', allow_blank=True)
    ws.add_data_validation(v15); ws.add_data_validation(vm)
    for r, it in enumerate(items, 2):
        a, b = (it["dacts"], it["copy"]) if it["ab"] == "DA" else (it["copy"], it["dacts"])
        vals = [it["id"], NAME[it["d"]], it["raw"], it["ref"], a, None, None, None, b, None, None, None, None]
        for j, v in enumerate(vals, 1):
            x = ws.cell(r, j, v); x.font = Font(name=F, size=11); x.border = B
            x.alignment = Alignment(wrap_text=True, vertical="top", horizontal="right" if j in (3, 4, 5, 9) else "center" if j not in (13,) else "left", readingOrder=2 if j in (3, 4, 5, 9) else 0)
            if j in (6, 7, 8, 10, 11, 12, 13): x.fill = IN
        for c in ("F", "G", "J", "K"): v15.add(f"{c}{r}")
        for c in ("H", "L"): vm.add(f"{c}{r}")
    ws.freeze_panes = "C2"
    if annot: ws.cell(1, 14, "Annotator ID").font = H; ws.cell(1, 14).fill = HF; ws.cell(2, 14, annot).font = Font(name=F)
    wb.save(path)
for k, it in enumerate(items, 1):
    it["id"] = f"H{k:03d}"; it["ab"] = rng.choice(["DA", "AD"])  # DA: A=DACTS
for a in ("A1", "A2", "A3"):
    ann(f"{OUT}/Annotation_sheet_{a}.xlsx", a)
wb = Workbook(); ws = wb.active; ws.title = "Key"
hdr = ["Item", "Dialect", "Test index", "Has marker", "Output A system", "Output B system"]
for j, h in enumerate(hdr, 1):
    x = ws.cell(1, j, h); x.font = H; x.fill = HF; ws.column_dimensions[x.column_letter].width = 16
for r, it in enumerate(items, 2):
    A, Bs = ("DACTS", "Source copy") if it["ab"] == "DA" else ("Source copy", "DACTS")
    for j, v in enumerate([it["id"], it["d"], it["i"], "Yes" if it["marker"] else "No", A, Bs], 1): ws.cell(r, j, v).font = Font(name=F)
ws2 = wb.create_sheet("Note"); ws2["A1"] = "Do not share this file with annotators. It maps each item to the blinded A/B systems. Test index is the 0-based line number in the dialect's test file."; ws2["A1"].font = Font(name=F); ws2.column_dimensions["A"].width = 110
wb.save(f"{OUT}/Key_DO_NOT_SHARE.xlsx")
print(len(items), sum(i["marker"] for i in items), {d: sum(i["d"] == d for i in items) for d in D}, sum(i["ab"] == "DA" for i in items))
