"""Supervised fine-tuning with LoRA (Proj2 recipe), loss only on the assistant answer.

Recipe (Proj2): r=8, alpha=16, dropout=0.05, target q_proj/v_proj, AdamW lr=2e-4,
effective batch 4, up to 5 epochs, early stopping on validation loss with patience 2.
Locally (Intel Arc XPU) the base is bf16 = LoRA; on a CUDA GPU pass --qlora for 4-bit NF4 = QLoRA.
"""
import argparse
import json
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model

from common import DATA, MODEL_ID, RESULTS, SEED, device_and_dtype, read_jsonl
from prompts import build_messages, target_json

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--patience", type=int, default=2)
ap.add_argument("--qlora", action="store_true")
ap.add_argument("--out", default=str(RESULTS / "lora_adapter"))
args = ap.parse_args()

random.seed(SEED)
torch.manual_seed(SEED)
dev, DTYPE = device_and_dtype()

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL_ID)
if args.qlora:  # Colab / NVIDIA path
    from transformers import BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=DTYPE)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map={"": 0})
    model = prepare_model_for_kbit_training(model)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE).to(dev)
model.gradient_checkpointing_enable()
model.enable_input_require_grads()

lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"],
                  task_type="CAUSAL_LM")
model = get_peft_model(model, lcfg)
for p in model.parameters():          # keep trainable LoRA weights in fp32 for stable AdamW updates
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()


def encode(row):
    """Prompt tokens get label -100 (no loss); answer tokens + <|im_end|> get loss."""
    prompt = tok.apply_chat_template(build_messages(row["pedido"]), add_generation_prompt=True, tokenize=False)
    answer = target_json(row) + tok.eos_token  # eos teaches the model to stop
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    a_ids = tok(answer, add_special_tokens=False).input_ids
    return torch.tensor(p_ids + a_ids), torch.tensor([-100] * len(p_ids) + a_ids)


train = [encode(r) for r in read_jsonl(DATA / "splits" / "train.jsonl")]
val = [encode(r) for r in read_jsonl(DATA / "splits" / "val.jsonl")]
print(f"train={len(train)} val={len(val)} prompt≈{len(train[0][0])} tokens")

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
steps_per_epoch = math.ceil(len(train) / args.batch)
total = steps_per_epoch * args.epochs
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 5) * max(0.0, 1 - s / total))


def loss_of(ids, labels):
    with torch.autocast(device_type=dev, dtype=DTYPE, enabled=dev != "cpu"):
        return model(input_ids=ids[None].to(dev), labels=labels[None].to(dev)).loss


@torch.no_grad()
def val_loss():
    model.eval()
    ls = [loss_of(i, l).item() for i, l in val]
    model.train()
    return sum(ls) / len(ls)


history = {"epoch": [], "train_loss": [], "val_loss": []}
best, bad, step = float("inf"), 0, 0
v0 = val_loss()
print(f"epoch 0 val_loss={v0:.4f}")
history["epoch"].append(0); history["train_loss"].append(None); history["val_loss"].append(v0)
model.train()
t_start = time.time()
for ep in range(1, args.epochs + 1):
    random.shuffle(train)
    run = 0.0
    for b in range(0, len(train), args.batch):      # micro-batch 1 + gradient accumulation = batch 4
        chunk = train[b:b + args.batch]
        for ids, labels in chunk:
            loss = loss_of(ids, labels) / len(chunk)
            loss.backward()
            run += loss.item() * len(chunk)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); sched.step(); opt.zero_grad(); step += 1
    tl, vl = run / len(train), val_loss()
    history["epoch"].append(ep); history["train_loss"].append(tl); history["val_loss"].append(vl)
    print(f"epoch {ep} train_loss={tl:.4f} val_loss={vl:.4f} ({time.time()-t_start:.0f}s)", flush=True)
    if vl < best - 1e-4:
        best, bad = vl, 0
        model.save_pretrained(args.out)              # keep the best adapter only
        print("  saved best adapter")
    else:
        bad += 1
        if bad >= args.patience:
            print(f"  early stopping (patience={args.patience})")
            break

history.update({"best_val_loss": best, "train_seconds": time.time() - t_start,
                "config": {**vars(args), "r": 8, "alpha": 16, "dropout": 0.05,
                           "target_modules": ["q_proj", "v_proj"], "device": dev}})
(RESULTS / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
print("done", json.dumps({"best_val_loss": best}))
