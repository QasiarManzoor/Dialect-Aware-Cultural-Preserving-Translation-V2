import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out=sys.argv[1]
labels=["Source\ncopy","DACTS\n(ours)","mT0","mT5","mBART","AraBART","AraT5\n(STL)","MTL-AraT5\n(+LahjaTube)"]
vals=[11.43,16.90,35.42,36.60,38.25,39.32,41.12,43.77]
cols=["#9ca8b5","#3f6daf"]+["#c65325"]*6
fig,ax=plt.subplots(figsize=(14.1,5.85),dpi=200)
ax.axvspan(-0.5,1.5,color="#3f6daf",alpha=0.07,zorder=0)
ax.axvspan(1.5,7.5,color="#c65325",alpha=0.06,zorder=0)
bars=ax.bar(range(len(vals)),vals,color=cols,width=0.8,zorder=2)
bars[-1].set_hatch("//"); bars[-1].set_edgecolor("white")
for i,v in enumerate(vals): ax.text(i,v+0.5,f"{v:.2f}",ha="center",va="bottom",fontsize=12)
ax.text(0.5,46,"CPU-only, no GPU",ha="center",color="#2f5ea8",fontsize=13,fontweight="bold")
ax.text(4.5,46,"GPU fine-tuned neural models (as reported)",ha="center",color="#c04a1c",fontsize=13,fontweight="bold")
ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels,fontsize=13)
ax.set_ylim(0,50); ax.set_xlim(-0.8,7.8); ax.set_ylabel("BLEU (Dial2MSA-Verified test)",fontsize=13)
ax.tick_params(axis="y",labelsize=13)
ax.grid(True,color="#dddddd",zorder=1); ax.set_axisbelow(True)
for s in ["top","right"]: ax.spines[s].set_visible(False)
ax.set_title("Positioning DACTS against published neural systems",fontsize=16)
plt.tight_layout(); plt.savefig(out); print("ok")
