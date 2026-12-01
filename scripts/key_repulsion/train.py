"""Fine-tune a CODI-style GPT-2 at a random latent depth, with or without key repulsion (repulsion.py).

Personal exploration, outside the course report. Both arms start from the same checkpoint, see the same examples in the
same order, and draw the same depth per update (uniform on --depth-min..--depth-max, Kuo et al.'s randomized loop
counts), on Stage 1's answer cross-entropy. The only difference is the penalty.

    ctrl   answer cross-entropy; the penalty is measured but not trained on
    rep    answer cross-entropy + --weight * key repulsion, thresholds from calibrate.py

The batch is large (the user's G4 rule): Stage 1's 2e-5 at batch 32 is carried over by Adam's square-root rule. A batch
that runs out of GPU memory is retried in smaller micro-batches with the same examples, so the recipe does not change.

    python scripts/key_repulsion/train.py --arm rep --tau tau.json --checkpoint <dir> --output <dir> --device cuda --bf16
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--arm", required=True, choices=("ctrl", "rep"))
parser.add_argument("--tau", type=Path, required=True, help="calibrate.py's JSON for this checkpoint")
parser.add_argument("--checkpoint", help="a directory holding pytorch_model.bin; the published CODI GPT-2 if omitted")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--train-file", type=Path,
                    default=Path(os.environ.get("DSA_DATA_DIR", ROOT / "data")) / "gsm_train.json")
parser.add_argument("--records", type=int, default=131_072)
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--micro-batch", type=int, help="default: the whole batch; halved automatically on out-of-memory")
parser.add_argument("--lr", type=float, help="default 2e-5 at batch 32 (Stage 1), scaled by sqrt(batch / 32)")
parser.add_argument("--warmup", type=float, default=0.03)
parser.add_argument("--depth-min", type=int, default=6)
parser.add_argument("--depth-max", type=int, default=16)
parser.add_argument("--budget", type=int, default=6)
parser.add_argument("--weight", type=float, default=1.0, help="rep: weight of the penalty")
parser.add_argument("--max-question-tokens", type=int, default=256)
parser.add_argument("--max-updates", type=int, help="stop early (smoke tests)")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--device", default="cuda")
parser.add_argument("--bf16", action="store_true")
parser.add_argument("--save-every", type=int, default=100)
parser.add_argument("--log-every", type=int, default=10)
args = parser.parse_args()
args.lr = 2e-5 * math.sqrt(args.batch / 32) if args.lr is None else args.lr
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
from dsa.bench.models.codi import CODIGPT2
from repulsion import latent_key_cosines, repulsion

calibration = json.loads(args.tau.read_text())
assert calibration["budget"] == args.budget, "the thresholds were set for another budget"
tau = torch.tensor(calibration["tau"])
random.seed(args.seed)
torch.manual_seed(args.seed)
codi = CODIGPT2(checkpoint=args.checkpoint, device=args.device)
model, projection, tokenizer, device = codi.model, codi.projection, codi.tokenizer, codi.device
assert tau.numel() == model.config.n_layer, "one threshold per layer"
model.train()
projection.train()
embed = model.get_input_embeddings()

# The same seeded sample and order for both arms (and Stage 1's selection rule).
source = json.loads(args.train_file.read_text())
examples = []
for i in random.Random(args.seed).sample(range(len(source)), len(source)):
    row = source[i]
    question = tokenizer.encode(row["question"].strip().replace("  ", " ")) + [codi.bot_id]
    if len(question) > args.max_question_tokens or not str(row["answer"]).strip():
        continue
    answer = [codi.eot_id] + tokenizer.encode(f"The answer is: {str(row['answer']).strip()}") + [tokenizer.eos_token_id]
    examples.append((question, answer))
    if len(examples) == args.records:
        break
del source
updates = len(examples) // args.batch
depth_rng = random.Random(args.seed + 1)
depths = [depth_rng.randint(args.depth_min, args.depth_max) for _ in range(updates)]
if args.max_updates:
    updates = min(updates, args.max_updates)

params = list(model.parameters()) + list(projection.parameters())
optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
warm = max(1, int(args.warmup * updates))
schedule = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lambda u: min((u + 1) / warm, max(0.0, (updates - u) / max(1, updates - warm))))


def forward_loss(batch, depth):
    """Answer cross-entropy and the penalty for one micro-batch, both as means over it."""
    width = len(batch)
    q_len = max(len(q) for q, _ in batch)
    a_len = max(len(a) for _, a in batch)
    pad = tokenizer.eos_token_id
    q_ids = torch.tensor([[pad] * (q_len - len(q)) + q for q, _ in batch], device=device)
    q_mask = torch.tensor([[0] * (q_len - len(q)) + [1] * len(q) for q, _ in batch], device=device)
    a_ids = torch.tensor([a + [pad] * (a_len - len(a)) for _, a in batch], device=device)
    a_mask = torch.tensor([[1] * len(a) + [0] * (a_len - len(a)) for _, a in batch], device=device)
    positions = (q_mask.cumsum(1) - 1).clamp(min=0)

    out = model(input_ids=q_ids, attention_mask=q_mask, position_ids=positions, use_cache=True, output_hidden_states=True)
    cache, latent = out.past_key_values, projection(out.hidden_states[-1][:, -1:, :])
    start, mask = positions[:, -1] + 1, q_mask
    for step in range(1, depth + 1):
        mask = torch.cat([mask, torch.ones(width, 1, dtype=mask.dtype, device=device)], 1)
        out = model(inputs_embeds=latent, past_key_values=cache, attention_mask=mask,
                    position_ids=(start + step - 1)[:, None], use_cache=True, output_hidden_states=True)
        cache = out.past_key_values
        latent = projection(out.hidden_states[-1][:, -1:, :])
    with contextlib.nullcontext() if args.arm == "rep" else torch.no_grad():
        penalty, stats = repulsion(latent_key_cosines(cache, q_len, depth), args.budget, tau)
    mask = torch.cat([mask, a_mask], 1)
    out = model(inputs_embeds=embed(a_ids), past_key_values=cache, attention_mask=mask,
                position_ids=start[:, None] + depth + torch.arange(a_len, device=device)[None], use_cache=False)
    target, keep = a_ids[:, 1:], a_mask[:, 1:].float()
    ce = F.cross_entropy(out.logits[:, :-1].float().reshape(-1, out.logits.shape[-1]), target.reshape(-1),
                         reduction="none").view(width, -1)
    ce = (ce * keep).sum() / keep.sum()
    loss = ce + args.weight * penalty if args.arm == "rep" else ce
    return loss, {"ce": float(ce)} | stats


micro = args.micro_batch or args.batch


def accumulate(batch, depth):
    """Gradients of the batch's mean loss, summed over micro-batches; returns the batch's mean stats."""
    optimizer.zero_grad(set_to_none=True)
    totals = {}
    for first in range(0, len(batch), micro):
        part = batch[first:first + micro]
        with torch.autocast("cuda", dtype=torch.bfloat16) if args.bf16 else contextlib.nullcontext():
            loss, stats = forward_loss(part, depth)
        (loss * len(part) / len(batch)).backward()
        for key, value in stats.items():
            totals[key] = totals.get(key, 0.0) + value * len(part) / len(batch)
    return totals


def train_update(batch, depth):
    """One optimizer step over `batch`; on out-of-memory, the whole update is redone at half the micro-batch."""
    global micro
    while True:
        try:
            return accumulate(batch, depth)
        except torch.cuda.OutOfMemoryError:
            if micro <= 8:
                raise
        micro //= 2  # outside the handler, so the failed attempt's graph is already released
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        print(f"out of memory: micro-batch now {micro}", flush=True)


def save_model(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    state = {f"codi.base_model.model.{k}": v.detach().cpu() for k, v in model.state_dict().items()
             if not k.endswith((".attn.bias", ".attn.masked_bias"))}
    state.update({f"prj.{k}": v.detach().cpu() for k, v in projection.state_dict().items()})
    torch.save(state, folder / "pytorch_model.bin")


args.output.mkdir(parents=True, exist_ok=True)
resume = args.output / "resume.pt"
done = 0
if resume.exists():
    saved = torch.load(resume, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"])
    projection.load_state_dict(saved["projection"])
    optimizer.load_state_dict(saved["optimizer"])
    schedule.load_state_dict(saved["schedule"])
    done, micro = saved["done"], saved["micro"]
    print(f"resuming at update {done}/{updates}", flush=True)
(args.output / "args.json").write_text(json.dumps(vars(args) | {"updates": updates, "examples": len(examples),
                                                                "tau": calibration["tau"]}, default=str, indent=1))
start_time = time.time()
with (args.output / "metrics.jsonl").open("a") as log:
    for update in range(done, updates):
        stats = train_update(examples[update * args.batch:(update + 1) * args.batch], depths[update])
        norm = torch.nn.utils.clip_grad_norm_(params, 2.0)
        optimizer.step()
        schedule.step()
        if update % args.log_every == 0 or update == updates - 1:
            line = {"update": update, "depth": depths[update], "grad_norm": round(float(norm), 3),
                    "lr": schedule.get_last_lr()[0], "micro": micro, "seconds": round(time.time() - start_time, 1)}
            line |= {k: round(v, 5) for k, v in stats.items()}
            if update == done and torch.cuda.is_available():
                line["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
            log.write(json.dumps(line) + "\n")
            log.flush()
            print(json.dumps(line), flush=True)
        if (update + 1) % args.save_every == 0 and update + 1 < updates:
            torch.save({"model": model.state_dict(), "projection": projection.state_dict(),
                        "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(), "done": update + 1,
                        "micro": micro}, resume.with_suffix(".tmp"))
            resume.with_suffix(".tmp").replace(resume)
save_model(args.output / "model")
resume.unlink(missing_ok=True)
print(f"{args.arm}: {updates} updates on {len(examples)} examples in {time.time() - start_time:.0f}s -> {args.output / 'model'}",
      flush=True)
