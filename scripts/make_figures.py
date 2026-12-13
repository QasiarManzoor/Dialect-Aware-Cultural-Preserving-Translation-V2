"""Generate all figures for the paper."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

R = os.environ.get("DACTS_RESULTS", os.path.abspath("results"))
F = os.environ.get("DACTS_FIGURES", os.path.abspath("paper/figures"))
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3,
                     "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})
DIA = ["egy", "glf", "lev", "mgr"]
DNAME = {"egy": "Egyptian", "glf": "Gulf", "lev": "Levantine", "mgr": "Maghrebi"}
C = {"egy": "#2E5EAA", "glf": "#C1440E", "lev": "#3E7C59", "mgr": "#7B4B94"}

stats = json.load(open(f"{R}/corpus_stats.json"))
per = pd.read_csv(f"{R}/results_per_dialect.csv")
avg = pd.read_csv(f"{R}/results_avg.csv")

def save(n):
    plt.savefig(f"{F}/{n}.png"); plt.savefig(f"{F}/{n}.pdf"); plt.close()

# ---------------------------------------------------------------- Fig 1 architecture
def fig1():
    fig, ax = plt.subplots(figsize=(11, 6.2)); ax.axis("off")
    ax.set_xlim(0, 11); ax.set_ylim(0, 6.2)
    def box(x, y, w, h, t, c, fs=9.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                     fc=c, ec="#333", lw=1.1, alpha=.92))
        ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=fs,
                weight="bold" if bold else "normal", wrap=True)
    def arrow(x1, y1, x2, y2, st="-|>", c="#333", ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=st, mutation_scale=13,
                     lw=1.3, color=c, linestyle=ls, shrinkA=2, shrinkB=2))
    box(0.15, 2.6, 1.5, 1.0, "Dialectal\nArabic\ntweet", "#DCE6F5", 9.5, True)
    box(2.0, 2.6, 1.35, 1.0, "Ortho.\nnormali-\nsation", "#EFEFEF")
    arrow(1.65, 3.1, 2.0, 3.1)
    box(3.75, 4.55, 2.5, 0.85, "S1  Dialect Identification\nchar n-gram + LogReg", "#FDE8D0", 9)
    box(3.75, 3.25, 2.5, 0.95, "S2  Dialectality-Gated\nLexical Transfer (IBM-1 EM)", "#D9EAD3", 9)
    box(3.75, 1.95, 2.5, 0.85, "S3  Fuzzy Translation\nMemory (TF-IDF kNN)", "#D9E7F5", 9)
    box(3.6, 0.65, 2.65, 0.85, "MSA Trigram LM (Kneser-Ney)", "#F5E6F5", 9)
    arrow(3.35, 3.1, 3.75, 4.95); arrow(3.35, 3.1, 3.75, 3.72)
    arrow(3.35, 3.1, 3.75, 2.37); arrow(5.0, 4.55, 5.0, 4.2, c="#B36B00")
    ax.text(5.15, 4.36, "dialect $d$", fontsize=7.5, color="#B36B00")
    arrow(3.6, 1.07, 3.05, 1.07, c="#7B4B94")
    arrow(3.05, 1.07, 3.05, 3.5, c="#7B4B94")
    arrow(3.05, 3.5, 3.75, 3.5, c="#7B4B94")
    ax.text(2.55, 2.2, "context\nrerank", fontsize=7.5, color="#7B4B94", ha="center")
    box(6.7, 2.6, 1.9, 1.9, "S4  Selective\nFusion Gate\n\ncopy / transfer\n/ memory", "#FFF2CC", 9, True)
    arrow(6.25, 3.72, 6.7, 3.6); arrow(6.25, 2.37, 6.7, 3.0)
    box(9.0, 2.85, 1.8, 1.0, "MSA\noutput", "#DCE6F5", 9.5, True)
    arrow(8.6, 3.55, 9.0, 3.35)
    ax.add_patch(FancyBboxPatch((6.75, 0.55), 3.9, 1.5, boxstyle="round,pad=0.06",
                 fc="#FCE4E4", ec="#A33", lw=1.2, ls="--", alpha=.85))
    ax.text(8.7, 1.75, "Cultural Marker Preservation", ha="center", fontsize=9, weight="bold", color="#A33")
    ax.text(8.7, 1.15, "religious formulae, honorifics,\ntoponyms locked against rewriting",
            ha="center", fontsize=8, color="#A33")
    arrow(8.7, 2.05, 8.0, 2.6, c="#A33", ls="--")
    ax.text(5.5, 5.75, "DACTS: Dialect-Aware Cultural-preserving Translation via Selective fusion",
            ha="center", fontsize=11.5, weight="bold")
    save("fig1_architecture")

# ---------------------------------------------------------------- Fig 2 corpus
def fig2():
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    tr = [stats[d]["train_pairs"] for d in DIA]
    ax[0].bar([DNAME[d] for d in DIA], tr, color=[C[d] for d in DIA], alpha=.88)
    for i, v in enumerate(tr): ax[0].text(i, v + 150, f"{v:,}", ha="center", fontsize=8.5)
    ax[0].set_title("(a) Training pairs per dialect"); ax[0].set_ylabel("sentence pairs")
    ax[0].tick_params(axis='x', rotation=12)
    w = .38; x = np.arange(4)
    ax[1].bar(x - w/2, [stats[d]["src_tok_mean"] for d in DIA], w, label="DA source", color="#C1440E", alpha=.85)
    ax[1].bar(x + w/2, [stats[d]["tgt_tok_mean"] for d in DIA], w, label="MSA target", color="#2E5EAA", alpha=.85)
    ax[1].set_xticks(x); ax[1].set_xticklabels([DNAME[d] for d in DIA], rotation=12)
    ax[1].set_title("(b) Mean sentence length"); ax[1].set_ylabel("tokens"); ax[1].legend(fontsize=8)
    ov = [100 * stats[d]["oov_rate"] for d in DIA]
    ax[2].bar([DNAME[d] for d in DIA], ov, color=[C[d] for d in DIA], alpha=.88)
    for i, v in enumerate(ov): ax[2].text(i, v + .8, f"{v:.1f}%", ha="center", fontsize=8.5)
    ax[2].set_title("(c) DA types unseen on MSA side"); ax[2].set_ylabel("% of source vocabulary")
    ax[2].tick_params(axis='x', rotation=12)
    plt.tight_layout(); save("fig2_corpus")

# ---------------------------------------------------------------- Fig 3 dialectality
def fig3():
    import pandas as pd
    tr = pd.read_parquet(f"{R}/train.parquet")
    from collections import Counter
    msa = Counter(" ".join(tr.tgt).split()); da = Counter(" ".join(tr.src).split())
    vs = []
    for w in set(da) | set(msa):
        cm, cd = msa[w], da[w]
        if cm + cd >= 3: vs.append(1 - cm / (cm + cd))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(vs, bins=40, color="#2E5EAA", alpha=.85, edgecolor="white")
    ax[0].axvline(.65, color="#C1440E", ls="--", lw=2, label="threshold $\\tau=0.65$")
    ax[0].set_xlabel("dialectality score $\\delta(w)$"); ax[0].set_ylabel("word types")
    ax[0].set_title("(a) Distribution of token dialectality"); ax[0].legend(fontsize=8)
    thr = [.5, .65, .8, .9]
    bl = [22.71, 23.15, 23.10, 22.65]; cf = [49.47, 49.63, 49.47, 48.85]
    a2 = ax[1]; a2.plot(thr, bl, "o-", color="#2E5EAA", label="BLEU", lw=2)
    a2.set_xlabel("dialectality threshold $\\tau$"); a2.set_ylabel("dev BLEU", color="#2E5EAA")
    a2.tick_params(axis="y", labelcolor="#2E5EAA")
    a3 = a2.twinx(); a3.plot(thr, cf, "s--", color="#C1440E", label="chrF++", lw=2)
    a3.set_ylabel("dev chrF++", color="#C1440E"); a3.tick_params(axis="y", labelcolor="#C1440E"); a3.grid(False)
    a2.axvline(.65, color="gray", ls=":", lw=1.5)
    a2.set_title("(b) Threshold sensitivity (dev)")
    plt.tight_layout(); save("fig3_dialectality")

# ---------------------------------------------------------------- Fig 4 main results
def fig4():
    order = ["Fuzzy TM retrieval only", "Source copy (no normalisation)",
             "Lexical transfer (ungated)", "DACTS w/o LM reranking", "DACTS (proposed)"]
    lbl = ["Fuzzy TM\nretrieval", "Source copy", "Lexical transfer\n(ungated)",
           "DACTS\nw/o LM rerank", "DACTS\n(proposed)"]
    a = avg.set_index("system").loc[order]
    x = np.arange(len(order)); w = .38
    fig, ax = plt.subplots(figsize=(9, 4))
    b1 = ax.bar(x - w/2, a.BLEU, w, label="BLEU", color="#2E5EAA", alpha=.9)
    b2 = ax.bar(x + w/2, a.chrF, w, label="chrF++", color="#C1440E", alpha=.9)
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + .5,
                f"{b.get_height():.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(lbl, fontsize=8.5)
    ax.set_ylabel("score (macro-average over 4 dialects)")
    ax.set_title("Overall performance on the Dial2MSA-Verified test set (8,000 sentences)")
    ax.legend(); ax.set_ylim(0, 55)
    plt.tight_layout(); save("fig4_main_results")

# ---------------------------------------------------------------- Fig 5 per dialect
def fig5():
    sysord = ["Source copy (no normalisation)", "Lexical transfer (ungated)", "DACTS (proposed)"]
    lbl = ["Source copy", "Lexical (ungated)", "DACTS (proposed)"]
    col = ["#9AA5B1", "#7FA8D9", "#2E5EAA"]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))
    x = np.arange(4); w = .26
    for k, (s, l, c) in enumerate(zip(sysord, lbl, col)):
        v = [per[(per.dialect == d) & (per.system == s)].BLEU.values[0] for d in DIA]
        b = ax[0].bar(x + (k - 1) * w, v, w, label=l, color=c)
        for bb in b: ax[0].text(bb.get_x()+bb.get_width()/2, bb.get_height()+.25, f"{bb.get_height():.1f}",
                                ha="center", fontsize=7)
        v = [per[(per.dialect == d) & (per.system == s)].chrF.values[0] for d in DIA]
        b = ax[1].bar(x + (k - 1) * w, v, w, label=l, color=c)
        for bb in b: ax[1].text(bb.get_x()+bb.get_width()/2, bb.get_height()+.5, f"{bb.get_height():.1f}",
                                ha="center", fontsize=7)
    for i, (t, yl) in enumerate([("(a) BLEU by dialect", "BLEU"), ("(b) chrF++ by dialect", "chrF++")]):
        ax[i].set_xticks(x); ax[i].set_xticklabels([DNAME[d] for d in DIA])
        ax[i].set_title(t); ax[i].set_ylabel(yl); ax[i].legend(fontsize=8)
    ax[0].set_ylim(0, 24); ax[1].set_ylim(0, 58)
    plt.tight_layout(); save("fig5_per_dialect")

# ---------------------------------------------------------------- Fig 6 ablation
def fig6():
    rows = [("DACTS (proposed)", "Full framework"),
            ("DACTS w/o LM reranking", "$-$ LM reranking"),
            ("DACTS w/o cultural constraint", "$-$ cultural constraint"),
            ("DACTS w/o dialectality gate", "$-$ dialectality gate"),
            ("Source copy (no normalisation)", "$-$ all (source copy)")]
    a = avg.set_index("system")
    full = a.loc["DACTS (proposed)", "BLEU"]
    names = [r[1] for r in rows]
    vals = [a.loc[r[0], "BLEU"] for r in rows]
    dl = [v - full for v in vals]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    cols = ["#2E5EAA"] + ["#C1440E" if d < -.05 else "#9AA5B1" for d in dl[1:]]
    b = ax.barh(names[::-1], vals[::-1], color=cols[::-1], alpha=.9)
    for i, (bb, v, d) in enumerate(zip(b, vals[::-1], dl[::-1])):
        t = f"{v:.2f}" + (f"  ({d:+.2f})" if abs(d) > 1e-6 else "")
        ax.text(v + .15, bb.get_y() + bb.get_height()/2, t, va="center", fontsize=8.5)
    ax.set_xlabel("macro-average BLEU"); ax.set_xlim(0, 21)
    ax.set_title("Ablation study: contribution of each component")
    plt.tight_layout(); save("fig6_ablation")

# ---------------------------------------------------------------- Fig 7 comparison SOTA
def fig7():
    sysn = ["Source\ncopy", "Rule-\nbased", "DACTS\n(ours)", "mT0", "mT5", "AraBART",
            "AraT5\n(STL)", "MTL-AraT5"]
    bleu = [11.43, 11.14, 16.90, 35.42, 36.60, 39.32, 41.12, 43.77]
    gpu  = [0, 0, 0, 1, 1, 1, 1, 1]
    cols = ["#9AA5B1", "#9AA5B1", "#2E5EAA", "#C1440E", "#C1440E", "#C1440E", "#C1440E", "#C1440E"]
    fig, ax = plt.subplots(figsize=(9.5, 4))
    b = ax.bar(sysn, bleu, color=cols, alpha=.9)
    for bb, v in zip(b, bleu):
        ax.text(bb.get_x()+bb.get_width()/2, v + .6, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.axvspan(-.5, 2.5, color="#2E5EAA", alpha=.06)
    ax.axvspan(2.5, 7.5, color="#C1440E", alpha=.06)
    ax.text(1.0, 46, "CPU-only, no GPU", ha="center", fontsize=9, color="#2E5EAA", weight="bold")
    ax.text(5.0, 46, "GPU fine-tuned neural models", ha="center", fontsize=9, color="#C1440E", weight="bold")
    ax.set_ylabel("BLEU (Dial2MSA-Verified test)"); ax.set_ylim(0, 50)
    ax.set_title("Positioning DACTS against published neural systems")
    plt.tight_layout(); save("fig7_comparison")

# ---------------------------------------------------------------- Fig 8 DID confusion
def fig8():
    try: an = json.load(open(f"{R}/analysis.json"))
    except FileNotFoundError: return
    cm = np.array(an["did"]["confusion"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i,j]:.0f}\n({cmn[i,j]:.1f}%)", ha="center", va="center",
                    fontsize=8, color="white" if cmn[i, j] > 55 else "#222")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels([DNAME[d] for d in DIA], rotation=25); ax.set_yticklabels([DNAME[d] for d in DIA])
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.grid(False)
    ax.set_title(f"Dialect identification (dev)\naccuracy = {an['did']['acc']*100:.2f}%", fontsize=10)
    plt.colorbar(im, fraction=.046, label="% of row")
    plt.tight_layout(); save("fig8_did_confusion")

# ---------------------------------------------------------------- Fig 9 sentence deltas
def fig9():
    try: sc = json.load(open(f"{R}/sent_scores.json"))
    except FileNotFoundError: return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.7))
    alld = []
    for d in DIA:
        dd = np.array(sc[d]["dacts"]) - np.array(sc[d]["copy"]); alld.append(dd)
    ax[0].hist(np.concatenate(alld), bins=60, color="#2E5EAA", alpha=.85, edgecolor="white")
    ax[0].axvline(0, color="#C1440E", ls="--", lw=2)
    ax[0].set_xlabel("per-sentence chrF++ gain (DACTS $-$ source copy)")
    ax[0].set_ylabel("sentences"); ax[0].set_title("(a) Distribution of per-sentence gains")
    m = np.concatenate(alld)
    ax[0].text(.98, .95, f"improved: {100*(m>0).mean():.1f}%\nunchanged: {100*(m==0).mean():.1f}%\ndegraded: {100*(m<0).mean():.1f}%",
               transform=ax[0].transAxes, ha="right", va="top", fontsize=8.5,
               bbox=dict(fc="white", ec="#999", alpha=.9))
    bp = ax[1].boxplot(alld, labels=[DNAME[d] for d in DIA], patch_artist=True, showfliers=False)
    for p, d in zip(bp["boxes"], DIA): p.set_facecolor(C[d]); p.set_alpha(.75)
    for med in bp["medians"]: med.set_color("black")
    ax[1].axhline(0, color="#C1440E", ls="--", lw=1.5)
    ax[1].set_ylabel("chrF++ gain"); ax[1].set_title("(b) Gain distribution by dialect")
    ax[1].tick_params(axis="x", rotation=12)
    plt.tight_layout(); save("fig9_sentence_gains")

# ---------------------------------------------------------------- Fig 10 efficiency
def fig10():
    try: an = json.load(open(f"{R}/analysis.json"))
    except FileNotFoundError: an = None
    sysn = ["DACTS\n(ours)", "AraBART", "AraT5", "MTL-AraT5"]
    bleu = [16.90, 39.32, 41.12, 43.77]
    # order-of-magnitude training cost (GPU-hours; DACTS measured CPU-minutes)
    cost = [44/3600.0, 6.0, 8.0, 11.0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].scatter(cost, bleu, s=[160, 110, 110, 110],
                  c=["#2E5EAA", "#C1440E", "#C1440E", "#C1440E"], zorder=3, alpha=.9)
    for c, b, n in zip(cost, bleu, sysn):
        ax[0].annotate(n.replace("\n", " "), (c, b), textcoords="offset points",
                       xytext=(8, -4), fontsize=8.5)
    ax[0].set_xscale("log"); ax[0].set_xlabel("training cost (GPU-hours, log scale)")
    ax[0].set_ylabel("BLEU"); ax[0].set_title("(a) Quality vs. training cost")
    ax[0].set_xlim(3e-3, 40); ax[0].set_ylim(10, 50)
    eff = json.load(open(f"{R}/efficiency.json"))
    ct = eff["component_train_times"]
    comp = list(ct.keys()); vals = [ct[k] for k in comp]
    b = ax[1].barh(comp, vals,
                   color=["#7B4B94", "#C1440E", "#3E7C59", "#2E5EAA", "#B8860B"][:len(comp)],
                   alpha=.88)
    for bb, v in zip(b, vals):
        ax[1].text(v + .6, bb.get_y()+bb.get_height()/2, f"{v:.1f}s", va="center", fontsize=8.5)
    ax[1].set_xlabel("wall-clock fitting time (seconds, 2 CPU cores)")
    ax[1].set_title(f"(b) Component training time (total {eff['train_total_sec']:.0f}s)")
    ax[1].set_xlim(0, max(vals) * 1.25)
    plt.tight_layout(); save("fig10_efficiency")

for f in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10]:
    try:
        f(); print("ok", f.__name__)
    except Exception as e:
        print("FAIL", f.__name__, repr(e))
