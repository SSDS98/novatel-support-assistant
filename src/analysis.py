"""Aggregate judge results and produce error-analysis material -> results/analysis.json + figures."""
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from common import CATEGORIAS, DATA, RESULTS, SEED, read_jsonl  # noqa: E402

CRITERIA = ["correcao", "completude", "tom", "proximo_passo"]
NAMES = {"b0": "B0 zero-shot", "b1": "B1 few-shot", "ft": "FT LoRA"}
rng = np.random.default_rng(SEED)
out = {}


def ci(v):
    v = np.asarray(v, float)
    bs = [rng.choice(v, len(v)).mean() for _ in range(1000)]
    return [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


# ---------------- judge rubric
jr = RESULTS / "judge_rubric.json"
if jr.exists():
    j = pd.DataFrame(json.loads(jr.read_text(encoding="utf-8")))
    j = j.dropna(subset=CRITERIA)
    for c in CRITERIA:
        j[c] = pd.to_numeric(j[c], errors="coerce").clip(1, 5)
    j["media"] = j[CRITERIA].mean(axis=1)
    out["judge_rubric"] = {s: {c: ci(g[c]) for c in CRITERIA + ["media"]} for s, g in j.groupby("system")}
    out["judge_rubric_by_class"] = j.groupby(["system", "categoria"])["media"].mean().unstack(0).round(2).to_dict()
    piv = j.pivot_table(index="id", columns="system", values="media")
    out["judge_wilcoxon"] = {}
    for a, b in (("b0", "b1"), ("b1", "ft"), ("b0", "ft")):
        if a in piv and b in piv:
            d = piv[b] - piv[a]
            out["judge_wilcoxon"][f"{a}_vs_{b}"] = {"mean_diff": float(d.mean()),
                                                     "p_value": float(wilcoxon(piv[a], piv[b]).pvalue) if d.any() else 1.0}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    systems = [s for s in ("b0", "b1", "ft") if s in out["judge_rubric"]]
    w = 0.8 / len(systems)
    colors = {"b0": "#9aa5b1", "b1": "#5b8def", "ft": "#e8743b"}
    for k, s in enumerate(systems):
        v = [out["judge_rubric"][s][c] for c in CRITERIA]
        x = np.arange(len(CRITERIA)) + k * w
        ax.bar(x, [a[0] for a in v], w, color=colors[s], label=NAMES[s],
               yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], capsize=3)
    ax.set_xticks(np.arange(len(CRITERIA)) + w * (len(systems) - 1) / 2,
                  ["Correção", "Completude", "Tom", "Próximo passo"])
    ax.set_ylim(1, 5.2); ax.set_ylabel("Nota do juiz (1–5)"); ax.legend(frameon=False, ncol=3)
    ax.set_title("LLM-as-a-judge (Qwen2.5-7B, referência), IC 95%")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(RESULTS / "figures" / "judge_rubric.png", dpi=150); plt.close(fig)

# ---------------- pairwise
jp = RESULTS / "judge_pairwise.json"
if jp.exists():
    p = json.loads(jp.read_text(encoding="utf-8"))
    cnt = Counter(r["winner"] for r in p)
    n = len(p)
    out["judge_pairwise_ft_vs_b1"] = {
        "n": n, "ft_wins": cnt["ft"], "b1_wins": cnt["b1"], "ties": cnt["empate"],
        "ft_win_rate": cnt["ft"] / n, "b1_win_rate": cnt["b1"] / n,
        "order_consistency": sum(r["consistent"] for r in p) / n,
        "position_A_preference": sum((r["order1"] == "ft") + (r["order2"] == "b1") for r in p) / (2 * n),
    }

# ---------------- error analysis (test set)
items = json.loads((RESULTS / "per_item.json").read_text(encoding="utf-8"))
gold = {r["id"]: r for r in read_jsonl(DATA / "splits" / "test.jsonl")}
ea = {}
for s in ("b0", "b1", "ft"):
    key = f"{s}_test"
    if key not in items:
        continue
    preds = {p["id"]: p for p in read_jsonl(RESULTS / "predictions" / f"{s}_test.jsonl")}
    it = items[key]
    conf = Counter((x["categoria"], x["constrained"]) for x in it if x["categoria"] != x["constrained"])
    conf_s = Counter((x["categoria"], x["strict"]) for x in it if x["categoria"] != x["strict"])
    worst = sorted(it, key=lambda x: (x["coverage"], x["bertscore"]))[:5]
    hall = [x for x in it if x["unsupported_claims"]]
    ea[s] = {
        "top_confusions_constrained": [[a, b, c] for (a, b), c in conf.most_common(6)],
        "top_confusions_strict": [[a, b, c] for (a, b), c in conf_s.most_common(6)],
        "coverage_by_class": {c: float(np.mean([x["coverage"] for x in it if x["categoria"] == c])) for c in CATEGORIAS},
        "hallucination_examples": [{"id": x["id"], "pedido": gold[x["id"]]["pedido"], "claims": x["unsupported_claims"],
                                    "resposta": preds[x["id"]]["pred_resposta"]} for x in hall[:6]],
        "worst_coverage_examples": [{"id": x["id"], "pedido": gold[x["id"]]["pedido"],
                                     "referencia": gold[x["id"]]["resposta"],
                                     "resposta": preds[x["id"]]["pred_resposta"], "coverage": x["coverage"]} for x in worst],
        "brazilian_portuguese_rate": float(np.mean([any(w in preds[i]["pred_resposta"].lower() for w in
                                                        (" você", "você ", "seu celular", " celular", "contato", "a gente", "aplicativo", "registro"))
                                                    for i in preds])),
    }
out["error_analysis"] = ea
(RESULTS / "analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "error_analysis"}, ensure_ascii=False, indent=2))
for s, v in ea.items():
    print(s, "coverage_by_class", {k: round(x, 2) for k, x in v["coverage_by_class"].items()},
          "| PT-BR rate", round(v["brazilian_portuguese_rate"], 2))
