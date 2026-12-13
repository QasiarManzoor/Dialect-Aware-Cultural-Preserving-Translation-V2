import sys, os, time, math, json, pickle, random
import numpy as np, torch, torch.nn as nn
import sentencepiece as spm
from sacrebleu.metrics import BLEU, CHRF
torch.set_num_threads(2); torch.manual_seed(42); random.seed(42); np.random.seed(42)
W = sys.argv[1]; BUDGET = float(sys.argv[2]); CKPTS = [float(x) for x in sys.argv[3].split(",")]
sp_ = pickle.load(open(f"{W}/split.pkl", "rb")); train, dev = sp_["train"], sp_["dev"]
OUTS = pickle.load(open(f"{W}/outputs.pkl", "rb"))
D = ["egy", "glf", "lev", "mgr"]
os.makedirs(f"{W}/nmt", exist_ok=True)
with open(f"{W}/nmt/spm_train.txt", "w") as f:
    for s in list(train.src) + list(train.tgt): f.write(s + "\n")
spm.SentencePieceTrainer.train(input=f"{W}/nmt/spm_train.txt", model_prefix=f"{W}/nmt/sp", vocab_size=8000,
    model_type="bpe", character_coverage=1.0, pad_id=0, unk_id=1, bos_id=2, eos_id=3, minloglevel=2)
sp = spm.SentencePieceProcessor(model_file=f"{W}/nmt/sp.model"); V = sp.get_piece_size()
TAG = {d: f"<{d}>" for d in D}  # no dialect tags: plain model
enc = lambda s: sp.encode(s)[:126]
tr = [(enc(s), enc(t)) for s, t in zip(train.src, train.tgt)]
class M(nn.Module):
    def __init__(s, d=256, L=3, h=4, ff=1024, p=0.1):
        super().__init__(); s.emb = nn.Embedding(V, d, padding_idx=0); s.pos = nn.Embedding(256, d); s.d = d
        s.tf = nn.Transformer(d, h, L, L, ff, p, batch_first=True, norm_first=True)
        s.out = nn.Linear(d, V); s.out.weight = s.emb.weight
        nn.init.normal_(s.emb.weight, 0, d ** -0.5); nn.init.normal_(s.pos.weight, 0, 0.02)
        with torch.no_grad(): s.emb.weight[0].zero_()
    def e(s, x): return s.emb(x) * math.sqrt(s.d) + s.pos(torch.arange(x.size(1))[None])
    def encode(s, x): return s.tf.encoder(s.e(x), src_key_padding_mask=(x == 0))
    def decode(s, y, mem, xm):
        T = y.size(1); cm = torch.triu(torch.full((T, T), float("-inf")), 1)
        return s.out(s.tf.decoder(s.e(y), mem, tgt_mask=cm, tgt_key_padding_mask=(y == 0), memory_key_padding_mask=xm))
    def forward(s, x, y): return s.decode(y, s.encode(x), x == 0)
m = M(); nparam = sum(p.numel() for p in m.parameters()); print("params", nparam, flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=7e-4, betas=(0.9, 0.98), weight_decay=0.01)
WARM = 800; sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min((st + 1) / WARM, (WARM / (st + 1)) ** 0.5))
lossf = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
def pad(seqs, bos=False, eos=False):
    seqs = [([2] if bos else []) + q + ([3] if eos else []) for q in seqs]; L = max(map(len, seqs))
    return torch.tensor([q + [0] * (L - len(q)) for q in seqs])
def batches(data, toks=3000):
    idx = sorted(range(len(data)), key=lambda i: len(data[i][0]) + random.random()); out, cur, mx = [], [], 0
    for i in idx:
        mx2 = max(mx, len(data[i][0]), len(data[i][1]) + 1)
        if cur and mx2 * (len(cur) + 1) > toks: out.append(cur); cur, mx2 = [], max(len(data[i][0]), len(data[i][1]) + 1)
        cur.append(i); mx = mx2
    if cur: out.append(cur)
    random.shuffle(out); return out
@torch.no_grad()
def translate(srcs, bs=128):
    m.eval(); res = [None] * len(srcs); order = sorted(range(len(srcs)), key=lambda i: len(srcs[i]))
    for b in range(0, len(order), bs):
        ids = order[b:b + bs]; x = pad([enc(srcs[i]) or [1] for i in ids]); xm = x == 0; mem = m.encode(x)
        y = torch.full((len(ids), 1), 2); done = torch.zeros(len(ids), dtype=torch.bool); maxl = int(x.size(1) * 1.5) + 5
        for _ in range(maxl):
            nxt = m.decode(y, mem, xm)[:, -1].argmax(-1); nxt[done] = 0; y = torch.cat([y, nxt[:, None]], 1); done |= nxt == 3
            if done.all(): break
        for k, i in enumerate(ids):
            q = [t for t in y[k, 1:].tolist() if t not in (0,)]; q = q[:q.index(3)] if 3 in q else q; res[i] = sp.decode(q)
    m.train(); return res
bleu, chrf = BLEU(), CHRF(word_order=2)
def evaluate(tag, train_s):
    R = {"train_seconds": train_s}; H = {}
    for d in D:
        o = OUTS[d]; h = translate(o["src"]); H[d] = h
        R[d] = dict(BLEU=bleu.corpus_score(h, o["refs"]).score, chrF=chrf.corpus_score(h, o["refs"]).score)
    R["macro"] = dict(BLEU=np.mean([R[d]["BLEU"] for d in D]), chrF=np.mean([R[d]["chrF"] for d in D]))
    print(tag, json.dumps({k: (round(v["BLEU"], 2), round(v["chrF"], 2)) if isinstance(v, dict) else round(v, 1) for k, v in R.items()}), flush=True)
    json.dump(R, open(f"{W}/nmt/result_{tag}.json", "w"), indent=1); pickle.dump(H, open(f"{W}/nmt/hyp_{tag}.pkl", "wb"))
devsrc, devtgt = dev.src.tolist(), dev.tgt.tolist()
def devchrf(): return CHRF(word_order=2).corpus_score(translate(devsrc), [devtgt]).score
t_train = 0.0; ck = list(CKPTS); best = -1; ep = 0; step = 0
while t_train < BUDGET:
    ep += 1
    for b in batches(tr):
        t0 = time.time()
        x = pad([tr[i][0] for i in b]); y = pad([tr[i][1] for i in b], bos=True, eos=True)
        loss = lossf(m(x, y[:, :-1]).reshape(-1, V), y[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step(); step += 1
        t_train += time.time() - t0
        if ck and t_train >= ck[0]:
            evaluate(f"t{int(ck.pop(0))}", t_train)
        if t_train >= BUDGET: break
    dc = devchrf(); print(f"epoch {ep} step {step} train_s {t_train:.0f} loss {loss.item():.3f} dev_chrF {dc:.2f}", flush=True)
    if dc > best: best = dc; torch.save(m.state_dict(), f"{W}/nmt/best.pt"); best_t = t_train; best_ep = ep
m.load_state_dict(torch.load(f"{W}/nmt/best.pt")); evaluate("best", best_t)
json.dump(dict(params=nparam, best_epoch=best_ep, best_dev_chrF=best, budget=BUDGET, vocab=V), open(f"{W}/nmt/meta.json", "w"))
print("DONE", flush=True)
