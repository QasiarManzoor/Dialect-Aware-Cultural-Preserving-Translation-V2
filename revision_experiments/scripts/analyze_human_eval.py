"""Analyse the completed DACTS human-evaluation sheets.

Usage:
    python analyze_human_eval.py Key_DO_NOT_SHARE.xlsx Annotation_sheet_A1.xlsx Annotation_sheet_A2.xlsx Annotation_sheet_A3.xlsx

Reports, per system (DACTS vs source copy) and per dialect:
  * mean adequacy and fluency (1-5) with 95% bootstrap confidence intervals,
  * the share of marker-bearing items judged "markers preserved",
  * a two-sided Wilcoxon signed-rank test of DACTS vs source copy on item means,
  * inter-annotator agreement as Krippendorff's alpha (ordinal for the 1-5 scales,
    nominal for the marker judgement).
Writes human_eval_results.csv next to the first annotation sheet.
"""
import sys, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SCALES = ["Adequacy", "Fluency"]


def load(key_path, sheets):
    key = pd.read_excel(key_path, sheet_name="Key")
    rows = []
    for path in sheets:
        a = pd.read_excel(path, sheet_name="Annotation")
        annot = str(a["Annotator ID"].dropna().iloc[0]) if "Annotator ID" in a else os.path.basename(path)
        a = a.merge(key, on="Item")
        for _, r in a.iterrows():
            for side in ("A", "B"):
                rows.append(dict(item=r["Item"], dialect=r["Dialect_y"], annotator=annot,
                                 system=r[f"Output {side} system"], has_marker=r["Has marker"] == "Yes",
                                 Adequacy=r[f"Adequacy {side}"], Fluency=r[f"Fluency {side}"],
                                 Markers=r[f"Markers {side}"]))
    df = pd.DataFrame(rows)
    for s in SCALES:
        df[s] = pd.to_numeric(df[s], errors="coerce")
    missing = df[SCALES].isna().sum().sum()
    if missing:
        print(f"warning: {missing} empty adequacy/fluency cells are ignored")
    return df


def krippendorff_alpha(data, metric="ordinal"):
    """data: 2-D array (annotators x units) with np.nan for missing values."""
    data = np.asarray(data, dtype=object)
    units = [[v for v in data[:, j] if not (isinstance(v, float) and np.isnan(v))] for j in range(data.shape[1])]
    units = [u for u in units if len(u) >= 2]
    values = sorted({v for u in units for v in u}, key=lambda x: (str(type(x)), x))
    idx = {v: i for i, v in enumerate(values)}
    k = len(values)
    o = np.zeros((k, k))
    for u in units:
        m = len(u)
        for a in range(m):
            for b in range(m):
                if a != b:
                    o[idx[u[a]], idx[u[b]]] += 1.0 / (m - 1)
    n_c = o.sum(1); n = n_c.sum()
    if metric == "nominal":
        d = 1 - np.eye(k)
    else:  # ordinal
        d = np.zeros((k, k))
        for c in range(k):
            for e in range(k):
                lo, hi = min(c, e), max(c, e)
                d[c, e] = (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2) ** 2
    do = (o * d).sum()
    de = (np.outer(n_c, n_c) * d).sum() / (n - 1)
    return 1 - do / de if de > 0 else float("nan")


def boot_ci(x, n=2000, seed=42):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def main(key_path, sheets):
    df = load(key_path, sheets)
    out = []
    item_means = df.groupby(["item", "dialect", "system"])[SCALES].mean().reset_index()
    for scope, sub in [("All", item_means)] + [(d, g) for d, g in item_means.groupby("dialect")]:
        for s in SCALES:
            piv = sub.pivot(index="item", columns="system", values=s).dropna()
            for sysname in ("DACTS", "Source copy"):
                lo, hi = boot_ci(piv[sysname])
                out.append(dict(scope=scope, measure=s, system=sysname, mean=piv[sysname].mean(), ci_low=lo, ci_high=hi, n_items=len(piv)))
            diff = piv["DACTS"] - piv["Source copy"]
            p = wilcoxon(piv["DACTS"], piv["Source copy"]).pvalue if (diff != 0).any() else 1.0
            out.append(dict(scope=scope, measure=s, system="DACTS - copy", mean=diff.mean(), p_wilcoxon=p, n_items=len(piv)))
    mk = df[df.has_marker & df.Markers.isin(["Yes", "No"])]
    for sysname, g in mk.groupby("system"):
        out.append(dict(scope="Marker items", measure="Markers preserved", system=sysname,
                        mean=(g.Markers == "Yes").mean(), n_items=g.item.nunique()))
    for s in SCALES:
        mat = df.pivot_table(index="annotator", columns=["item", "system"], values=s, aggfunc="first")
        out.append(dict(scope="Agreement", measure=s, system="Krippendorff alpha (ordinal)", mean=krippendorff_alpha(mat.values.astype(float))))
    mat = df[df.has_marker].pivot_table(index="annotator", columns=["item", "system"], values="Markers", aggfunc="first")
    out.append(dict(scope="Agreement", measure="Markers", system="Krippendorff alpha (nominal)",
                    mean=krippendorff_alpha(mat.where(mat.notna(), np.nan).values, metric="nominal")))
    res = pd.DataFrame(out)
    path = os.path.join(os.path.dirname(os.path.abspath(sheets[0])), "human_eval_results.csv")
    res.to_csv(path, index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(res.round(3).to_string(index=False))
    print("\nsaved", path)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
