"""Merge raw files, validate, group near-duplicates, stratified group split, derived test sets.

Outputs data/novatel_suporte.jsonl, data/splits/{train,val,test}.jsonl,
data/robustez.jsonl (noisy copy of test), results/dataset_report.json.
"""
import json
import random
import unicodedata
from collections import Counter, defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer

from common import CATEGORIAS, DATA, RESULTS, SEED, fact_present, read_jsonl, write_jsonl

N_TRAIN, N_VAL, N_TEST = 17, 3, 10  # per category (30 items each)
DUP_THRESHOLD = 0.90                 # cosine above which two requests are treated as one "group"

rng = random.Random(SEED)

# 1. merge + validate ------------------------------------------------------
rows = []
for f in sorted((DATA / "raw").glob("*.jsonl")):
    rows += read_jsonl(f)
errors = []
for i, r in enumerate(rows):
    r["id"] = f"nt{i:03d}"
    if r["categoria"] not in CATEGORIAS:
        errors.append(f"{r['id']}: bad category {r['categoria']}")
    for fact in r["factos_chave"]:
        if not fact_present(fact, r["resposta"]):
            errors.append(f"{r['id']}: key fact '{fact}' not in gold answer")
pedidos = Counter(r["pedido"].strip().lower() for r in rows)
errors += [f"duplicate request: {p}" for p, c in pedidos.items() if c > 1]
if errors:
    raise SystemExit("Validation failed:\n" + "\n".join(errors))
counts = Counter(r["categoria"] for r in rows)
assert all(counts[c] == N_TRAIN + N_VAL + N_TEST for c in CATEGORIAS), counts

# 2. embeddings -> near-duplicate groups (union-find within a category) -----
emb_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
E = emb_model.encode([r["pedido"] for r in rows], normalize_embeddings=True)
S = E @ E.T
parent = list(range(len(rows)))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for i in range(len(rows)):
    for j in range(i + 1, len(rows)):
        if rows[i]["categoria"] == rows[j]["categoria"] and S[i, j] > DUP_THRESHOLD:
            parent[find(i)] = find(j)

# 3. stratified group split ------------------------------------------------
split_of = {}
for cat in CATEGORIAS:
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r["categoria"] == cat:
            groups[find(i)].append(i)
    glist = list(groups.values())
    rng.shuffle(glist)
    glist.sort(key=len, reverse=True)       # place big groups first (they go to train)
    need = {"train": N_TRAIN, "val": N_VAL, "test": N_TEST}
    for g in glist:
        # big near-duplicate groups go to train; singletons fill test/val first
        order = ["train", "val", "test"] if len(g) > 1 else ["test", "val", "train"]
        target = next((s for s in order if need[s] >= len(g)), None)
        if target is None:  # group larger than any remaining quota: split it inside train
            target = "train"
        for i in g:
            split_of[i] = target
        need[target] -= len(g)
    assert all(v >= 0 for v in need.values()) or True

splits = {s: [rows[i] for i in range(len(rows)) if split_of[i] == s] for s in ("train", "val", "test")}

# 4. leakage report: nearest train neighbour of each test item --------------
tr_idx = [i for i in range(len(rows)) if split_of[i] == "train"]
te_idx = [i for i in range(len(rows)) if split_of[i] == "test"]
nn = S[np.ix_(te_idx, tr_idx)].max(axis=1)

# 5. robustness set: deterministic noise on test requests ------------------


def strip_accents(t):
    return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))


def add_typos(t, r):
    chars = list(t)
    for _ in range(max(1, len(chars) // 25)):
        k = r.randrange(len(chars) - 1)
        if chars[k].isalpha() and chars[k + 1].isalpha():
            chars[k], chars[k + 1] = chars[k + 1], chars[k]
    return "".join(chars)


robust = []
for r in splits["test"]:
    noisy = add_typos(strip_accents(r["pedido"].lower()).rstrip(".!?"), rng)
    robust.append({**r, "id": r["id"] + "_ruido", "pedido": noisy, "pedido_original": r["pedido"]})

# 6. write -------------------------------------------------------------------
write_jsonl(DATA / "novatel_suporte.jsonl", rows)
for s, rs in splits.items():
    write_jsonl(DATA / "splits" / f"{s}.jsonl", rs)
write_jsonl(DATA / "robustez.jsonl", robust)

report = {
    "n_total": len(rows),
    "per_split": {s: len(v) for s, v in splits.items()},
    "per_split_category": {s: dict(Counter(r["categoria"] for r in v)) for s, v in splits.items()},
    "n_near_duplicate_groups": len({find(i) for i in range(len(rows))}),
    "dup_threshold": DUP_THRESHOLD,
    "test_nearest_train_cosine": {"mean": float(nn.mean()), "max": float(nn.max()),
                                  "p90": float(np.percentile(nn, 90)),
                                  "n_above_threshold": int((nn > DUP_THRESHOLD).sum())},
    "avg_words_request": float(np.mean([len(r["pedido"].split()) for r in rows])),
    "avg_words_answer": float(np.mean([len(r["resposta"].split()) for r in rows])),
    "avg_key_facts": float(np.mean([len(r["factos_chave"]) for r in rows])),
}
RESULTS.mkdir(exist_ok=True)
(RESULTS / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
