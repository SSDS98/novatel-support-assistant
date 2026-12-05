"""Smoke test: download models, run one LoRA step + generation on Intel XPU, check Ollama judge."""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
dev = "xpu" if torch.xpu.is_available() else "cpu"
print("device:", dev, torch.xpu.get_device_name(0) if dev == "xpu" else "")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev)
model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                         target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
model.print_trainable_parameters()

msgs = [{"role": "user", "content": "Estou sem internet em casa desde ontem."},
        {"role": "assistant", "content": "Lamentamos. Desligue o router 30 segundos e volte a ligar."}]
ids = tok.apply_chat_template(msgs, return_tensors="pt", return_dict=True)["input_ids"].to(dev)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
t = time.time()
for _ in range(3):
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward(); opt.step(); opt.zero_grad()
torch.xpu.synchronize() if dev == "xpu" else None
print(f"3 train steps ok, loss={loss.item():.3f}, {time.time()-t:.1f}s")

model.eval()
p = tok.apply_chat_template([{"role": "user", "content": "A minha fatura veio mais alta. Porquê?"}],
                            add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(dev)
t = time.time()
with torch.no_grad():
    out = model.generate(p, max_new_tokens=80, do_sample=False)
print(f"generation {time.time()-t:.1f}s:", tok.decode(out[0, p.shape[1]:], skip_special_tokens=True))

from sentence_transformers import SentenceTransformer
emb = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
print("embeddings ok", emb.encode(["olá"]).shape)

from bert_score import score
P, R, F = score(["Olá, tudo bem"], ["Olá, está tudo bem"], model_type="bert-base-multilingual-cased")
print("bertscore ok", float(F[0]))

import ollama
r = ollama.chat(model="qwen2.5:7b-instruct", messages=[{"role": "user", "content": "Reply with just 'ok'."}],
                options={"temperature": 0})
print("ollama judge:", r["message"]["content"])
