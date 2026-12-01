"""Set key repulsion's per-layer thresholds tau_l from the base model, before any training.

Runs the frozen model's latent loop to --depth steps on --questions training questions and measures, per layer, the
head-averaged key cosine c_l(i, j) between latent entries. Later pairs (j > budget, i < j) are split by soft dedup's own
near-copy test on the fed latents (cosine >= 0.95). The rule, fixed before training:

    tau_l = the --quantile quantile of c_l over later near-copy pairs

so with the default 0.05 the penalty starts out firing on 95% of the pairs soft dedup would merge, and on few others.
Writes <output> as JSON: tau per layer, and the quantiles of each pair group for the record.

    python scripts/key_repulsion/calibrate.py --checkpoint <dir> --output tau.json --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", help="a CODI-format directory (pytorch_model.bin); the published CODI GPT-2 if omitted")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--train-file", type=Path,
                    default=Path(os.environ.get("DSA_DATA_DIR", ROOT / "data")) / "gsm_train.json")
parser.add_argument("--questions", type=int, default=512)
parser.add_argument("--depth", type=int, default=16)
parser.add_argument("--budget", type=int, default=6)
parser.add_argument("--quantile", type=float, default=0.05)
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--seed", type=int, default=1234, help="a different draw from the training sample's seed")
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
from dsa.bench.models.codi import CODIGPT2
from repulsion import later_pairs, latent_key_cosines

codi = CODIGPT2(checkpoint=args.checkpoint, device=args.device)
model, projection, tokenizer, device = codi.model, codi.projection, codi.tokenizer, codi.device
source = json.loads(args.train_file.read_text())
picked = random.Random(args.seed).sample(range(len(source)), args.questions)
questions = [tokenizer.encode(source[i]["question"].strip().replace("  ", " ")) + [codi.bot_id] for i in picked]
del source

groups = {"within": [], "later_copy": [], "later_other": []}  # each: list of [layers, pairs] tensors
copies = []
with torch.no_grad():
    for first in range(0, len(questions), args.batch):
        chunk = questions[first:first + args.batch]
        width, q_len = len(chunk), max(len(q) for q in chunk)
        pad = tokenizer.eos_token_id
        ids = torch.tensor([[pad] * (q_len - len(q)) + q for q in chunk], device=device)
        mask = torch.tensor([[0] * (q_len - len(q)) + [1] * len(q) for q in chunk], device=device)
        positions = (mask.cumsum(1) - 1).clamp(min=0)
        out = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True, output_hidden_states=True)
        cache, latent, start, fed = out.past_key_values, projection(out.hidden_states[-1][:, -1:, :]), positions[:, -1] + 1, []
        for step in range(1, args.depth + 1):
            mask = torch.cat([mask, torch.ones(width, 1, dtype=mask.dtype, device=device)], 1)
            out = model(inputs_embeds=latent, past_key_values=cache, attention_mask=mask,
                        position_ids=(start + step - 1)[:, None], use_cache=True, output_hidden_states=True)
            cache = out.past_key_values
            fed.append(latent[:, 0])
            latent = projection(out.hidden_states[-1][:, -1:, :])
        sims = latent_key_cosines(cache, q_len, args.depth).cpu()  # [layers, batch, n, n]
        z = F.normalize(torch.stack(fed, 1).float(), dim=-1)
        near = ((z @ z.transpose(1, 2)) >= 0.95).cpu()  # [batch, n, n]
        later = later_pairs(args.depth, args.budget)
        within = torch.ones(args.depth, args.depth, dtype=torch.bool).tril(-1)
        within[args.budget:] = False
        for row in range(width):
            groups["within"].append(sims[:, row][:, within])
            groups["later_copy"].append(sims[:, row][:, later & near[row]])
            groups["later_other"].append(sims[:, row][:, later & ~near[row]])
            copies.append(float((near[row] & later).any(1)[args.budget:].float().mean()))
        print(f"{first + width}/{len(questions)}", flush=True)

summary, tau = {}, []
qs = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])
for name, parts in groups.items():
    values = torch.cat(parts, 1)  # [layers, pairs]
    summary[name] = {"pairs": int(values.shape[1]),
                     "quantiles_by_layer": [[round(float(x), 4) for x in values[layer].quantile(qs)]
                                            for layer in range(values.shape[0])] if values.shape[1] else None}
    if name == "later_copy":
        assert values.shape[1], "no later near-copies: the rule has nothing to calibrate on"
        tau = [round(float(values[layer].quantile(args.quantile)), 4) for layer in range(values.shape[0])]
result = {"checkpoint": args.checkpoint or "zen-E/CODI-gpt2", "questions": args.questions, "depth": args.depth,
          "budget": args.budget, "quantile": args.quantile, "tau": tau,
          "later_entries_near_copy": round(sum(copies) / len(copies), 4),
          "quantile_levels": [float(x) for x in qs], "groups": summary}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=1))
print(f"later entries that are near-copies (fed-latent cosine >= 0.95): {result['later_entries_near_copy']:.1%}")
print("layer  tau    within-6 median  later near-copy median  later other median")
for layer in range(len(tau)):
    med = lambda g: summary[g]["quantiles_by_layer"][layer][2] if summary[g]["quantiles_by_layer"] else float("nan")
    print(f"{layer:>5}  {tau[layer]:.3f}  {med('within'):>15.3f}  {med('later_copy'):>22.3f}  {med('later_other'):>18.3f}")
print(f"-> {args.output}")
