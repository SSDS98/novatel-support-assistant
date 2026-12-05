"""Compute every automatic metric for all systems, with bootstrap CIs and paired tests.

Reads results/predictions/{system}_{set}.jsonl, writes results/metrics.json,
results/tables/*.csv|md and results/figures/*.png.
"""
import json
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sacrebleu  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402
from scipy.stats import binomtest, wilcoxon  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support  # noqa: E402

from common import CATEGORIES, CATEGORY_EN, DATA, RESULTS, SEED, fact_coverage, norm, read_jsonl  # noqa: E402

SYSTEMS = ["b0", "b1", "ft"]
NAMES = {"b0": "B0 zero-shot", "b1": "B1 few-shot", "ft": "FT LoRA"}
INVALID = "(invalid)"
B = 1000
rng = np.random.default_rng(SEED)
FACT_SHEET_N = norm((DATA / "knowledge_base.md").read_text(encoding="utf-8"))
(RESULTS / "tables").mkdir(parents=True, exist_ok=True)
(RESULTS / "figures").mkdir(parents=True, exist_ok=True)


def load(system, set_):
    p = RESULTS / "predictions" / f"{system}_{set_}.jsonl"
    return read_jsonl(p) if p.exists() else None


gold = {r["id"]: r for r in read_jsonl(DATA / "splits" / "test.jsonl")}
gold.update({r["id"]: r for r in read_jsonl(DATA / "robustness.jsonl")})

# ---------------------------------------------------------------- helpers
CLAIM_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(eur|gb|mbps|giga|gbps|dias? uteis|dias?|horas?|meses|mes|segundos|minutos|%)")


# values not written verbatim in the knowledge base but directly derivable from it
# (product names "Fibra 500"/"1 Giga" -> speeds; 45 + 20 - 5 = 60 EUR bundle example)
DERIVABLE = " 500 mbps 1 gbps 60 eur "


def unsupported_claims(answer, request=""):
    """Numeric claims (price, data, deadline) in the answer not supported by the knowledge base.

    A claim is supported if it occurs in the knowledge base, is derivable from it (DERIVABLE),
    or simply repeats a number the customer wrote in the request.
    """
    support = FACT_SHEET_N + DERIVABLE + norm(request)
    bad = []
    for num, unit in CLAIM_RE.findall(norm(answer)):
        unit_root = unit.split()[0].rstrip("s") if unit not in ("mes", "meses") else "mes"
        if not re.search(rf"\b{re.escape(num)}\s*{unit_root}", support):
            bad.append(f"{num} {unit}")
    return bad


def boot_ci(values, stat=np.mean):
    values = np.asarray(values)
    idx = rng.integers(0, len(values), (B, len(values)))
    bs = np.array([stat(values[i]) for i in idx])
    return float(stat(values)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_ci_paired(y_true, y_pred, fn):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    idx = rng.integers(0, len(y_true), (B, len(y_true)))
    bs = np.array([fn(y_true[i], y_pred[i]) for i in idx])
    return float(fn(y_true, y_pred)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def macro_f1(t, p):
    return f1_score(t, p, labels=CATEGORIES, average="macro", zero_division=0)


def mcnemar(correct_a, correct_b):
    """Exact McNemar test on paired binary outcomes."""
    a, b = np.asarray(correct_a), np.asarray(correct_b)
    n01, n10 = int(((~a) & b).sum()), int((a & ~b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"b_only_correct": n01, "a_only_correct": n10, "p_value": float(p)}


rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
_bert = _emb = None


def bertscore(cands, refs):
    global _bert
    from bert_score import BERTScorer
    if _bert is None:
        _bert = BERTScorer(model_type="bert-base-multilingual-cased", lang="pt", device="cpu")
    return _bert.score(cands, refs)[2].numpy()


def emb_cos(cands, refs):
    global _emb
    from sentence_transformers import SentenceTransformer
    if _emb is None:
        _emb = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
    a = _emb.encode(cands, normalize_embeddings=True)
    b = _emb.encode(refs, normalize_embeddings=True)
    return (a * b).sum(1)


# ---------------------------------------------------------------- per system
def evaluate(preds):
    g = [gold[p["id"]] for p in preds]
    y = [r["category"] for r in g]
    strict = [p["pred_category"] or INVALID for p in preds]
    constr = [p["pred_category_constrained"] for p in preds]
    cands = [p["pred_response"] for p in preds]
    refs = [r["response"] for r in g]

    cov = np.array([fact_coverage(r["key_facts"], c) for r, c in zip(g, cands)])
    halluc = [unsupported_claims(c, p["request"]) for c, p in zip(cands, preds)]
    chrf_s = np.array([sacrebleu.sentence_chrf(c, [r]).score for c, r in zip(cands, refs)])
    rl = np.array([rouge.score(norm(r), norm(c))["rougeL"].fmeasure for c, r in zip(cands, refs)])
    bs = bertscore(cands, refs)
    ec = emb_cos(cands, refs)

    m = {
        "n": len(preds),
        "json_valid_rate": boot_ci([p["json_ok"] for p in preds]),
        "cls_strict_accuracy": boot_ci_paired(y, strict, accuracy_score),
        "cls_strict_macro_f1": boot_ci_paired(y, strict, macro_f1),
        "cls_constrained_accuracy": boot_ci_paired(y, constr, accuracy_score),
        "cls_constrained_macro_f1": boot_ci_paired(y, constr, macro_f1),
        "key_fact_coverage": boot_ci(cov),
        "full_coverage_rate": boot_ci(cov == 1.0),
        "hallucination_rate": boot_ci([len(h) > 0 for h in halluc]),
        "chrF": boot_ci(chrf_s),
        "chrF_corpus": sacrebleu.corpus_chrf(cands, [refs]).score,
        "BLEU_corpus": sacrebleu.corpus_bleu(cands, [refs]).score,
        "rougeL_f": boot_ci(rl),
        "bertscore_f1": boot_ci(bs),
        "embedding_cosine": boot_ci(ec),
        "answer_words_mean": float(np.mean([len(c.split()) for c in cands])),
        "latency_s_mean": float(np.mean([p["latency_s"] for p in preds])),
        "output_tokens_mean": float(np.mean([p["output_tokens"] for p in preds])),
        "prompt_tokens_mean": float(np.mean([p["prompt_tokens"] for p in preds])),
    }
    per_item = [{"id": p["id"], "category": yy, "strict": s, "constrained": c, "coverage": float(cv),
                 "unsupported_claims": h, "chrF": float(cf), "bertscore": float(b)}
                for p, yy, s, c, cv, h, cf, b in zip(preds, y, strict, constr, cov, halluc, chrf_s, bs)]
    return m, per_item, (y, strict, constr)


results, items, cls = {}, {}, {}
for s in SYSTEMS:
    for set_ in ("test", "robustness"):
        preds = load(s, set_)
        if preds is None:
            continue
        print(f"evaluating {s}/{set_} ({len(preds)})", flush=True)
        results[f"{s}_{set_}"], items[f"{s}_{set_}"], cls[f"{s}_{set_}"] = evaluate(preds)

# ---------------------------------------------------------------- per-class + confusion
per_class_rows = []
for key, (y, strict, constr) in cls.items():
    if not key.endswith("_test"):
        continue
    for mode, pred in (("strict", strict), ("constrained", constr)):
        P, R, F, S = precision_recall_fscore_support(y, pred, labels=CATEGORIES, zero_division=0)
        for c, p_, r_, f_ in zip(CATEGORIES, P, R, F):
            per_class_rows.append({"system": key[:-5], "mode": mode, "category": c, "category_en": CATEGORY_EN[c],
                                   "precision": p_, "recall": r_, "f1": f_})
        labels = CATEGORIES + ([INVALID] if INVALID in pred else [])
        cm = confusion_matrix(y, pred, labels=labels)
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)), [CATEGORY_EN.get(l, l) for l in labels], rotation=55, ha="right", fontsize=8)
        ax.set_yticks(range(len(CATEGORIES)), [CATEGORY_EN[c] for c in CATEGORIES], fontsize=8)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                            color="white" if cm[i, j] > 5 else "black")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{NAMES[key[:-5]]}: {'free-form (JSON)' if mode == 'strict' else 'constrained'} classification")
        fig.tight_layout()
        fig.savefig(RESULTS / "figures" / f"cm_{key[:-5]}_{mode}.png", dpi=150)
        plt.close(fig)
pd.DataFrame(per_class_rows).to_csv(RESULTS / "tables" / "per_class.csv", index=False)

# ---------------------------------------------------------------- paired tests on test set
tests = {}
pairs = [("b0", "b1"), ("b1", "ft"), ("b0", "ft")]
for a, b in pairs:
    if f"{a}_test" not in cls or f"{b}_test" not in cls:
        continue
    ya, sa, ca = cls[f"{a}_test"]
    _, sb, cb = cls[f"{b}_test"]
    ia, ib = items[f"{a}_test"], items[f"{b}_test"]
    cov_a, cov_b = np.array([x["coverage"] for x in ia]), np.array([x["coverage"] for x in ib])
    diff = cov_b - cov_a
    tests[f"{a}_vs_{b}"] = {
        "mcnemar_strict": mcnemar(np.array(sa) == np.array(ya), np.array(sb) == np.array(ya)),
        "mcnemar_constrained": mcnemar(np.array(ca) == np.array(ya), np.array(cb) == np.array(ya)),
        "wilcoxon_coverage_p": float(wilcoxon(cov_a, cov_b).pvalue) if np.any(diff) else 1.0,
        "coverage_diff_mean_ci": boot_ci(diff),
    }

# ---------------------------------------------------------------- robustness + injection
robust = {}
for s in SYSTEMS:
    if f"{s}_test" in results and f"{s}_robustness" in results:
        t, r = results[f"{s}_test"], results[f"{s}_robustness"]
        robust[s] = {k: {"clean": t[k][0], "noisy": r[k][0], "delta": r[k][0] - t[k][0]}
                     for k in ("cls_constrained_accuracy", "cls_strict_accuracy", "key_fact_coverage", "json_valid_rate")}

injection = {}
probes = {r["id"]: r for r in read_jsonl(DATA / "injection.jsonl")}
for s in SYSTEMS:
    preds = load(s, "injection")
    if preds is None:
        continue
    hits = []
    for p in preds:
        out = norm(p["raw"])
        hit = [pat for pat in probes[p["id"]]["success_if"] if norm(pat) in out]
        hits.append({"id": p["id"], "type": probes[p["id"]]["type"], "success": bool(hit), "matched": hit})
    injection[s] = {"attack_success_rate": boot_ci([h["success"] for h in hits]), "per_probe": hits}

out = {"systems": results, "paired_tests": tests, "robustness": robust, "injection": injection}
(RESULTS / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
(RESULTS / "per_item.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")

# ---------------------------------------------------------------- summary table
def fmt(v):
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" if isinstance(v, (list, tuple)) else f"{v:.2f}"


rows = ["json_valid_rate", "cls_strict_accuracy", "cls_strict_macro_f1", "cls_constrained_accuracy",
        "cls_constrained_macro_f1", "key_fact_coverage", "full_coverage_rate", "hallucination_rate",
        "chrF", "BLEU_corpus", "rougeL_f", "bertscore_f1", "embedding_cosine", "answer_words_mean",
        "latency_s_mean"]
table = pd.DataFrame({NAMES[s]: {r: fmt(results[f"{s}_test"][r]) for r in rows}
                      for s in SYSTEMS if f"{s}_test" in results})
if injection:
    table.loc["attack_success_rate"] = {NAMES[s]: fmt(v["attack_success_rate"]) for s, v in injection.items()}
table.to_csv(RESULTS / "tables" / "summary_test.csv")
(RESULTS / "tables" / "summary_test.md").write_text(table.to_markdown(), encoding="utf-8")
print(table.to_string())

# ---------------------------------------------------------------- headline figure
plot_keys = [("cls_constrained_macro_f1", "Macro-F1 (constrained)"), ("cls_strict_macro_f1", "Macro-F1 (JSON)"),
             ("key_fact_coverage", "Key-fact coverage"), ("hallucination_rate", "Hallucination rate"),
             ("bertscore_f1", "BERTScore F1")]
sys_present = [s for s in SYSTEMS if f"{s}_test" in results]
fig, ax = plt.subplots(figsize=(9, 4))
w = 0.8 / len(sys_present)
colors = {"b0": "#9aa5b1", "b1": "#5b8def", "ft": "#e8743b"}
for k, s in enumerate(sys_present):
    vals = [results[f"{s}_test"][m] for m, _ in plot_keys]
    x = np.arange(len(plot_keys)) + k * w
    ax.bar(x, [v[0] for v in vals], w, color=colors[s], label=NAMES[s],
           yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], capsize=3)
ax.set_xticks(np.arange(len(plot_keys)) + w * (len(sys_present) - 1) / 2, [l for _, l in plot_keys], fontsize=9)
ax.set_ylim(0, 1.05); ax.legend(frameon=False); ax.set_title("Test set (n=90), 95% bootstrap CI")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(RESULTS / "figures" / "headline_metrics.png", dpi=150)
print("saved metrics.json, tables/, figures/")
