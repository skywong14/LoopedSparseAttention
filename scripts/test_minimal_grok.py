import sys, time, math, argparse, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.loop_attention import LoopAttention, LoopAttentionConfig, ZeroCenteredRMSNorm

def gen_batch(bsz, v, k_chains, mode, dev):
    ents = torch.rand((bsz, v), device=dev).topk(3 * k_chains, dim=-1).indices.view(bsz, k_chains, 3)
    f1, f2 = ents[:, :, :2], ents[:, :, 1:]
    if mode == "example2":
        p1 = torch.rand((bsz, k_chains), device=dev).argsort(-1)
        p2 = torch.rand((bsz, k_chains), device=dev).argsort(-1)
        f1 = torch.gather(f1, 1, p1.unsqueeze(-1).expand(-1, -1, 2))
        f2 = torch.gather(f2, 1, p2.unsqueeze(-1).expand(-1, -1, 2))
        facts = torch.cat([f1, f2], dim=1).reshape(bsz, 4 * k_chains)
    else:
        facts = torch.cat([f1, f2], dim=1)
        p = torch.rand((bsz, 2 * k_chains), device=dev).argsort(-1)
        facts = torch.gather(facts, 1, p.unsqueeze(-1).expand(-1, -1, 2)).reshape(bsz, 4 * k_chains)
    bos = torch.full((bsz, 1), v, dtype=torch.long, device=dev)
    qmark = torch.full((bsz, 1), v + 1, dtype=torch.long, device=dev)
    qi = torch.randint(0, k_chains, (bsz,), device=dev)
    bi = torch.arange(bsz, device=dev)
    q_src = ents[bi, qi, 0].unsqueeze(1)
    return torch.cat([bos, facts, q_src, qmark], dim=1), ents[bi, qi, 1], ents[bi, qi, 2]

class AttnLayer(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h; self.dh = d // h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))
    def forward(self, x, mask=None):
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, self.h, self.dh).unbind(2)
        ao = F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2), attn_mask=mask, is_causal=(mask is None)).transpose(1,2).reshape(b, n, d)
        x = x + self.o(ao)
        return x + self.mlp(self.ln2(x))

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cfg", required=True)
args = ap.parse_args()

torch.manual_seed(42)
dev = torch.device("cuda")
V = 30; K = 5; D = 128; N = 1 + 4 * K + 2  # 23 tokens!

emb = nn.Embedding(V + 4, D, device=dev)
pos = nn.Embedding(32, D, device=dev)
ln_f = nn.LayerNorm(D, device=dev)
head = nn.Linear(D, V + 4, bias=False, device=dev)

if args.cfg in ("ex2_untied", "shuf_untied", "mix_untied"):
    nn.init.normal_(emb.weight, 0, 0.02); nn.init.normal_(pos.weight, 0, 0.02); nn.init.normal_(head.weight, 0, 0.02)
    layers = nn.ModuleList([AttnLayer(D, 1).to(dev) for _ in range(3)])
    for m in layers.modules():
        if isinstance(m, nn.Linear): nn.init.normal_(m.weight, 0, 0.02)
    lr = 3e-4
elif args.cfg == "shuf_tied":
    nn.init.normal_(emb.weight, 0, 1.0 / math.sqrt(D)); nn.init.normal_(pos.weight, 0, 0.02)
    head.weight = emb.weight
    layers = nn.ModuleList([AttnLayer(D, 4).to(dev) for _ in range(3)])
    lr = 1e-3
elif args.cfg == "loop_T2":
    nn.init.normal_(emb.weight, 0, 0.02); nn.init.normal_(pos.weight, 0, 0.02); nn.init.normal_(head.weight, 0, 0.02)
    loc = AttnLayer(D, 4).to(dev)
    gn = ZeroCenteredRMSNorm(D).to(dev)
    ga = LoopAttention(LoopAttentionConfig(hidden_size=D, num_attention_heads=4, num_key_value_heads=1, head_dim=32, mode="dense", num_rounds=2, r_block=4, n_sink=4, w_local=4, B_total=8, bridge_rank=32)).to(dev)
    with torch.no_grad():
        ga.q_norm.weight.fill_(1.0); ga.k_norm.weight.fill_(1.0)
    mn = nn.LayerNorm(D, device=dev)
    mlp = nn.Sequential(nn.Linear(D, 4*D), nn.ReLU(), nn.Linear(4*D, D)).to(dev)
    layers = nn.ModuleList([loc, gn, ga, mn, mlp])
    lr = 5e-4

# Build 2-token fact local mask for loop_T2: pos 0 self, pairs (1,2), (3,4), ..., (21,22) query pair!
idx = torch.arange(N, device=dev)
r_i, c_i = idx[:, None], idx[None, :]
pair_id = torch.zeros(N, dtype=torch.long, device=dev)
pair_id[1:] = (torch.arange(N - 1, device=dev) // 2) + 1
loc_mask = ((pair_id[:, None] == pair_id[None, :]) & (c_i <= r_i)).view(1, 1, N, N)
km = torch.zeros((1, N), dtype=torch.bool, device=dev); km[:, -2:] = True

params = list({id(p): p for p in list(emb.parameters())+list(pos.parameters())+list(layers.parameters())+list(ln_f.parameters())+list(head.parameters())}.values())
opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99), weight_decay=0.01)
dmode = "example2" if args.cfg == "ex2_untied" else "shuffled"

t0 = time.monotonic()
for s in range(1, 10001):
    ids, t1, t2 = gen_batch(512, V, K, dmode, dev)
    x = emb(ids) + pos(torch.arange(N, device=dev)).unsqueeze(0)
    if args.cfg == "loop_T2":
        x = layers[0](x, mask=loc_mask)
        ao, _ = layers[2](layers[1](x), keep_mask=km.expand(512, -1))
        x = x + ao
        x = x + layers[4](layers[3](x))
    else:
        for l in layers: x = l(x)
    if args.cfg == "mix_untied":
        # pos -2 ([SRC-T]) predicts t1 (1-hop!), pos -1 (?) predicts t2 (2-hop!)
        loss = 0.5 * F.cross_entropy(head(ln_f(x[:, -2])), t1) + 0.5 * F.cross_entropy(head(ln_f(x[:, -1])), t2)
    else:
        loss = F.cross_entropy(head(ln_f(x[:, -1])), t2)
    opt.zero_grad(); loss.backward(); opt.step()
    if s % 1000 == 0:
        with torch.no_grad():
            ei, et1, et2 = gen_batch(1024, V, K, dmode, dev)
            ex = emb(ei) + pos(torch.arange(N, device=dev)).unsqueeze(0)
            if args.cfg == "loop_T2":
                ex = layers[0](ex, mask=loc_mask)
                eao, _ = layers[2](layers[1](ex), keep_mask=km.expand(1024, -1))
                ex = ex + eao
                ex = ex + layers[4](layers[3](ex))
            else:
                for l in layers: ex = l(ex)
            acc2 = (head(ln_f(ex[:, -1])).argmax(-1) == et2).float().mean().item()
            acc1 = (head(ln_f(ex[:, -2])).argmax(-1) == et1).float().mean().item()
        print(f"[{args.name}] s={s:5d} dt={time.monotonic()-t0:4.1f}s loss={loss.item():.4f} k1={acc1:.3f} k2={acc2:.3f}", flush=True)
