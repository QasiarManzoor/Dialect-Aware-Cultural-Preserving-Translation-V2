"""Integrity and supplementary statistics for the completed human-evaluation sheets.

Usage: python human_eval_diagnostics.py <Key_DO_NOT_SHARE.xlsx> <A1.xlsx> <A2.xlsx> <A3.xlsx> [<blank sheet for text check>]

Reports: completeness; whether source/reference/output text was left unchanged; consistency on
identical A/B pairs; per-annotator system means; pairwise Spearman correlations; exact two-sided
Wilcoxon p-values overall and per dialect; agreement on the direction of the fluency difference;
the distribution of item-level DACTS adequacy; and marker judgements split into lexicon and
non-lexicon items.
"""
import sys, itertools, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_human_eval import load, krippendorff_alpha

key_path, sheets = sys.argv[1], sys.argv[2:5]
blank = sys.argv[5] if len(sys.argv) > 5 else None
key = pd.read_excel(key_path, sheet_name="Key")
raw = {os.path.basename(p): pd.read_excel(p, sheet_name="Annotation") for p in sheets}
TEXT = ["Item", "Dialect", "Source tweet", "Reference (MSA)", "Output A", "Output B"]
JUDG = ["Adequacy A", "Fluency A", "Markers A", "Adequacy B", "Fluency B", "Markers B"]
print("== Completeness and integrity")
orig = pd.read_excel(blank, sheet_name="Annotation") if blank else None
for name, df in raw.items():
    empty = {c: int(df[c].isna().sum()) for c in JUDG}
    same = all((df[c].astype(str) == orig[c].astype(str)).all() for c in TEXT) if orig is not None else "not checked"
    m = df.merge(key, on="Item"); ident = m["Output A"].astype(str) == m["Output B"].astype(str)
    cons = all(((m[f"{x} A"].fillna("NA") == m[f"{x} B"].fillna("NA"))[ident]).all() for x in ("Adequacy", "Fluency", "Markers"))
    print(f"{name}: rows {len(df)} | empty {empty} | text unchanged: {same} | identical pairs {int(ident.sum())}, rated identically: {cons}")
df = load(key_path, sheets)
im = df.groupby(["item", "dialect", "system"])[["Adequacy", "Fluency"]].mean().reset_index()
print("\n== Exact two-sided Wilcoxon p-values (DACTS vs source copy, item means)")
for s in ["Adequacy", "Fluency"]:
    p = im.pivot(index="item", columns="system", values=s)
    print(f"{s}: all {wilcoxon(p['DACTS'], p['Source copy']).pvalue:.2e}", end="")
    for d, g in im.groupby("dialect"):
        q = g.pivot(index="item", columns="system", values=s); print(f" | {d} {wilcoxon(q['DACTS'], q['Source copy']).pvalue:.2e}", end="")
    print()
print("\n== Per annotator")
w = df.pivot_table(index=["annotator", "item"], columns="system", values=["Adequacy", "Fluency"]).reset_index()
for a, g in w.groupby("annotator"):
    dfl = g[("Fluency", "DACTS")] - g[("Fluency", "Source copy")]; dad = g[("Adequacy", "DACTS")] - g[("Adequacy", "Source copy")]
    print(f"{a}: adequacy DACTS {g[('Adequacy','DACTS')].mean():.2f} / copy {g[('Adequacy','Source copy')].mean():.2f} | "
          f"fluency DACTS {g[('Fluency','DACTS')].mean():.2f} / copy {g[('Fluency','Source copy')].mean():.2f} | "
          f"DACTS more fluent {np.mean(dfl>0):.3f}, equal {np.mean(dfl==0):.3f}, less {np.mean(dfl<0):.3f} | DACTS less adequate {np.mean(dad<0):.3f}")
print("\n== Pairwise Spearman correlation over all 400 outputs")
for s in ["Adequacy", "Fluency"]:
    v = df.pivot_table(index="annotator", columns=["item", "system"], values=s)
    for x, y in itertools.combinations(v.index, 2):
        print(f"{s} {x}-{y}: {pd.Series(v.loc[x].values).corr(pd.Series(v.loc[y].values), method='spearman'):.3f}")
sign = w.assign(s=np.sign(w[("Fluency", "DACTS")] - w[("Fluency", "Source copy")])).pivot(index="annotator", columns="item", values="s")
print(f"\nKrippendorff alpha on the direction of the fluency difference (nominal): {krippendorff_alpha(sign.values.astype(float), 'nominal'):.3f}")
da = im[im.system == "DACTS"].Adequacy
print(f"Item-level DACTS adequacy (mean of 3): =5 {np.mean(da==5):.3f} | >=4 {np.mean(da>=4):.3f} | <=3 {np.mean(da<=3):.3f}")
print("\n== Marker judgements (blank = no marker in the annotator's view)")
mk = df[df.Markers.isin(["Yes", "No"])]
print("items judged to contain a marker, per annotator:", mk[mk.system == "DACTS"].groupby("annotator").item.nunique().to_dict())
for label, sub in [("lexicon items", mk[mk.has_marker]), ("non-lexicon items", mk[~mk.has_marker]), ("all judged items", mk)]:
    for sysn, g in sub.groupby("system"):
        print(f"{label:18s} {sysn:12s} preserved {np.mean(g.Markers=='Yes'):.3f} (n={len(g)})")
