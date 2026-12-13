import sys, json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W, EFF, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
pts = []
for tag in ["t44", "t600", "best"]:
    r = json.load(open(f"{W}/nmt/result_{tag}.json")); pts.append((r["train_seconds"], r["macro"]["BLEU"], tag))
eff = json.load(open(EFF))["component_train_times"]
fig, (a, b) = plt.subplots(1, 2, figsize=(14.1, 5.2), dpi=200, gridspec_kw={"width_ratios": [1.15, 1]})
xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
a.plot(xs, ys, "-o", color="#c65325", lw=2, ms=8, label="CPU Transformer (from scratch)", zorder=3)
lab = {"t44": "44 s", "t600": "10 min", "best": "best ≤ 1 h"}
off = {"t44": (8, 8), "t600": (-40, 12), "best": (-95, 10)}
for x, y, t in pts: a.annotate(f"{lab[t]}: {y:.2f}", (x, y), textcoords="offset points", xytext=off[t], fontsize=11, color="#8a3510")
a.plot([44], [16.90], "s", color="#3f6daf", ms=11, label="DACTS", zorder=4)
a.annotate("DACTS, 44 s: 16.90", (44, 16.90), textcoords="offset points", xytext=(10, -16), fontsize=11, color="#2f5ea8")
a.axhline(11.43, color="#9ca8b5", ls=":", lw=1.5); a.text(3800, 11.43 + 0.6, "source copy 11.43", ha="right", fontsize=10, color="#6b7785")
a.axhline(41.12, color="#555", ls="--", lw=1.2); a.text(3800, 41.12 - 2.2, "AraT5 41.12 (GPUs, 6.4× more data; reference only)", ha="right", fontsize=10, color="#444")
a.set_xscale("log"); a.set_xlim(20, 5000); a.set_ylim(-2, 45)
a.set_xlabel("training time on 2 CPU cores (seconds, log scale)", fontsize=12); a.set_ylabel("test BLEU (macro-average)", fontsize=12)
a.set_title("(a) Quality vs. measured training time, same data and hardware", fontsize=13)
a.grid(True, color="#e3e3e3"); a.legend(loc="center right", fontsize=11, frameon=False)
names = list(eff.keys()); vals = [eff[k] for k in names]
order = sorted(range(len(names)), key=lambda i: vals[i])
cols = {"MSA trigram LM": "#8e6fb5", "S1 dialect ID": "#c65325", "S2 lexical transfer": "#4f8a6b", "S3 fuzzy memory": "#3f6daf", "S4 fusion gate": "#d9a31a"}
b.barh([names[i] for i in order], [vals[i] for i in order], color=[cols.get(names[i], "#888") for i in order])
for k, i in enumerate(order): b.text(vals[i] + 0.4, k, f"{vals[i]:.1f}s", va="center", fontsize=11)
b.set_xlabel("wall-clock fitting time (seconds, 2 CPU cores)", fontsize=12); b.set_title(f"(b) DACTS component training time (total {sum(vals):.0f} s)", fontsize=13)
b.set_xlim(0, max(vals) * 1.2); b.grid(True, axis="x", color="#e3e3e3")
for ax in (a, b):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=11)
plt.tight_layout(); plt.savefig(OUT); print("saved")
