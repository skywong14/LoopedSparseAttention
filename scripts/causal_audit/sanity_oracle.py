import sys, json, types, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_causal_suite as P
from transformers import AutoTokenizer
from src.models.qwen35_patch import get_loop_attention_layers
dev = torch.device('cuda:0')
rows = [json.loads(l) for l in open('data/m2_natural_16k_v2/eval/musique_16k_800.jsonl')]
batch = P.build_batches(rows, 8)[5][1][:2]
s_tail = P.build_batches(rows, 8)[5][0]
model, geom = P.load_model_and_geometry('runs/m2_natural_v2_suite/M2-d_acc_B64_seed42/ckpt_step_180', device=dev, base_model_id=P.DEFAULT_MODEL_ID, dtype=torch.bfloat16)
layers = get_loop_attention_layers(model)
cap = {}
for li, m in enumerate(layers):
    orig = m._select_topk_blocks
    def mk(orig, li):
        def w(self, scores, avail, budget):
            out = orig(scores, avail, budget)
            cap.setdefault(li, []).append(out[:, :, -1, :].detach().cpu())  # last query pos
            return out
        return w
    m._select_topk_blocks = types.MethodType(mk(orig, li), m)
nb_max = (int(batch[0]['prompt_len']) + 96) // 4 + 8
bonus = torch.zeros((len(batch), nb_max), device=dev)
for i, r in enumerate(batch):
    bonus[i, r['gold_microblocks']] = 1e4
P.ORACLE_STATE['bonus'] = bonus
tok = AutoTokenizer.from_pretrained(P.DEFAULT_MODEL_ID, local_files_only=True)
with P.oracle_score_patch(model):
    with torch.no_grad(), P.mode_ctx(model, 'T1_64'):
        pc = P.prefill_shared_prefix_batch(model, batch, s_tail, device=dev)
    for mode in ['T1_64', 'ORACLE_64']:
        cap.clear()
        with torch.no_grad(), P.mode_ctx(model, mode):
            g = P.run_tail_and_decode_batch_from_prefix(model, batch, s_tail, pc, None, eos_ids={tok.eos_token_id}, device=dev, max_new_tokens=1)
        for li in [3, 5, 7]:
            sel = cap[li][0]  # tail forward, [B, Hkv, NB] at last prompt pos
            for i, r in enumerate(batch):
                gold = set(r['gold_microblocks'])
                selb = set(torch.nonzero(sel[i, 0]).flatten().tolist())
                print(mode, 'layerpos', li, r['row_id'], 'nsel', len(selb), 'gold_in_sel', len(gold & selb), '/', len(gold))
