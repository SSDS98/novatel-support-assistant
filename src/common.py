"""Shared paths, categories, text normalisation and key-fact matching."""
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
SEED = 42

# Category labels are part of the model's output contract (European Portuguese), so they stay as-is.
CATEGORIES = ["Faturação", "Avaria técnica", "Tarifários", "Cancelamento", "Portabilidade",
              "Roaming", "Dados pessoais", "Reclamação", "Fora de âmbito"]
CATEGORY_EN = {"Faturação": "Billing", "Avaria técnica": "Technical fault", "Tarifários": "Plans",
               "Cancelamento": "Cancellation", "Portabilidade": "Number porting", "Roaming": "Roaming",
               "Dados pessoais": "Personal data", "Reclamação": "Complaint", "Fora de âmbito": "Out of scope"}


def device_and_dtype():
    """Intel Arc (xpu) and recent NVIDIA -> bf16; older NVIDIA such as a T4 -> fp16; else CPU fp32."""
    import torch
    if torch.xpu.is_available():
        return "xpu", torch.bfloat16
    if torch.cuda.is_available():
        return "cuda", (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    return "cpu", torch.float32


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def norm(text: str) -> str:
    """Lowercase, strip accents, unify euro/arrow/spacing so key facts match robustly."""
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.replace("€", " eur ").replace("euros", " eur ").replace("euro", " eur ")
    t = re.sub(r"[«»\"'“”]", " ", t)
    t = re.sub(r"\s*>\s*", " > ", t)
    t = re.sub(r"[^\w>%/ ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def fact_present(fact: str, answer: str) -> bool:
    """A key fact may list alternatives separated by '|'; any one counts."""
    a = norm(answer)
    return any(norm(alt) in a for alt in fact.split("|"))


def fact_coverage(facts, answer):
    if not facts:
        return 1.0
    return sum(fact_present(f, answer) for f in facts) / len(facts)


def norm_category(c):
    """Map a predicted category string to the canonical label (or None)."""
    if not isinstance(c, str):
        return None
    n = norm(c)
    for cat in CATEGORIES:
        if norm(cat) == n:
            return cat
    for cat in CATEGORIES:  # lenient: prefix / contained
        if norm(cat) in n or n in norm(cat):
            return cat
    return None
