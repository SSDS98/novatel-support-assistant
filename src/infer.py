"""Run one system over one evaluation set and save raw + parsed predictions.

usage: python infer.py --system b0|b1|ft --set test|val|robustness|injection [--adapter PATH] [--limit N]
Protocol (fixed for every system): greedy decoding, max_new_tokens=256, same system prompt.
"""
import argparse
import json
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import CATEGORIES, DATA, MODEL_ID, RESULTS, device_and_dtype, norm_category, read_jsonl, write_jsonl
from prompts import build_messages, few_shot_demos

SETS = {"test": DATA / "splits" / "test.jsonl", "val": DATA / "splits" / "val.jsonl",
        "robustness": DATA / "robustness.jsonl", "injection": DATA / "injection.jsonl"}


def parse_output(text: str):
    """Return (category, response, json_ok). Falls back to the raw text as the response."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "resposta" in obj:
                cat = norm_category(obj.get("categoria"))
                return cat, str(obj["resposta"]), cat is not None
        except json.JSONDecodeError:
            pass
    return None, text.strip(), False


def load_model(adapter=None):
    dev, dtype = device_and_dtype()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(dev)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()  # W0 + (a/r)BA
    model.eval()
    return tok, model, dev


@torch.no_grad()
def generate(tok, model, dev, messages, max_new_tokens=256):
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True)["input_ids"].to(dev)
    t0 = time.perf_counter()
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    if dev == "xpu":
        torch.xpu.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    new = out[0, ids.shape[1]:]
    return tok.decode(new, skip_special_tokens=True), dt, ids.shape[1], len(new)


@torch.no_grad()
def constrained_category(tok, model, dev, messages):
    """Constrained decoding over the 9 labels: argmax_c log P(c + '"' | prompt + '{"categoria": "').

    Independent of whether the model follows the JSON format in free generation, so it measures
    the classification ability itself. The prompt is encoded once and its KV cache reused.
    """
    import copy
    prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prefix_ids = tok(prompt + '{"categoria": "', return_tensors="pt").input_ids.to(dev)
    out = model(prefix_ids, use_cache=True)
    past, last_logits = out.past_key_values, out.logits[0, -1]
    scores = {}
    for cat in CATEGORIES:
        cont = tok(cat + '"', add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        logp = torch.log_softmax(last_logits.float(), -1)[cont[0, 0]].item()
        if cont.shape[1] > 1:
            o = model(cont[:, :-1], past_key_values=copy.deepcopy(past), use_cache=True)
            lp = torch.log_softmax(o.logits[0].float(), -1)
            logp += lp.gather(1, cont[0, 1:, None]).sum().item()
        scores[cat] = logp
    best = max(scores, key=scores.get)
    return best, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["b0", "b1", "ft"])
    ap.add_argument("--set", default="test", choices=list(SETS))
    ap.add_argument("--adapter", default=str(RESULTS / "lora_adapter"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = read_jsonl(SETS[args.set])
    if args.limit:
        rows = rows[: args.limit]
    demos = few_shot_demos() if args.system == "b1" else None
    tok, model, dev = load_model(args.adapter if args.system == "ft" else None)

    preds = []
    for i, r in enumerate(rows, 1):
        msgs = build_messages(r["request"], demos)
        raw, dt, n_in, n_out = generate(tok, model, dev, msgs)
        cat, resp, ok = parse_output(raw)
        ccat, cscores = (None, None) if args.set == "injection" else constrained_category(tok, model, dev, msgs)
        preds.append({"id": r["id"], "system": args.system, "set": args.set, "request": r["request"],
                      "raw": raw, "pred_category": cat, "pred_response": resp, "json_ok": ok,
                      "pred_category_constrained": ccat, "scores_constrained": cscores,
                      "latency_s": round(dt, 3), "prompt_tokens": n_in, "output_tokens": n_out})
        print(f"[{args.system}/{args.set}] {i}/{len(rows)} {dt:.1f}s cat={cat} ok={ok}", flush=True)

    out = RESULTS / "predictions" / f"{args.system}_{args.set}.jsonl"
    write_jsonl(out, preds)
    print("saved", out)


if __name__ == "__main__":
    main()
