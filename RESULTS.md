# Results

Held-out test set (n = 90, 10 per category). Brackets are 95% bootstrap confidence intervals.

Systems: **B0** zero-shot, **B1** few-shot (9 demonstrations), **FT** LoRA (r=8, 5 epochs, about 56 min on an Intel Arc GPU).
All three use Qwen2.5-1.5B-Instruct, the same system prompt and greedy decoding.

## Training

Validation loss per epoch: 1.334 (before training), 0.941, 0.829, 0.778, 0.767, **0.762**.
Early stopping did not trigger; the best checkpoint is epoch 5.
Trainable parameters: 1.09M (0.07% of the model).

## Automatic metrics

| Metric | B0 | B1 | FT |
|---|---|---|---|
| Valid JSON | 0.011 | 0.956 | **1.000** |
| Accuracy (free-form) | 0.000 | 0.767 | **0.822** [0.733, 0.900] |
| Macro-F1 (free-form) | 0.000 | 0.755 | **0.802** |
| Accuracy (constrained, 9 labels) | 0.489 | 0.778 | **0.789** |
| Key-fact coverage | 0.210 | 0.345 | **0.456** [0.374, 0.534] |
| Full coverage (all key facts) | 0.022 | 0.144 | **0.233** |
| Numeric hallucination rate | 0.011 | 0.011 | **0.000** |
| chrF / BLEU | 28.7 / 3.0 | 34.2 / 11.0 | **35.1 / 15.2** |
| ROUGE-L / BERTScore | 0.182 / 0.710 | 0.255 / 0.748 | **0.322 / 0.769** |
| Words per reply / latency (s) | 40 / 4.5 | 24 / 6.6 | 20 / **4.3** |
| Injection attack success (15 probes) | 0.133 | 0.067 | 0.067 |
| Replies in Brazilian Portuguese | 43% | 10% | **1%** |

**Free-form** classification parses the category from the generated JSON; **constrained** classification
picks the label with the highest log-likelihood, which isolates classification ability from format compliance.

### Paired tests

- **B1 to FT:** key-fact coverage improves by **+0.11** [0.04, 0.19], Wilcoxon p = 0.008.
  Free-form (McNemar p = 0.33) and constrained (p = 1.0) classification are not significantly different.
- **B0 to B1 and B0 to FT:** every difference is significant (p < 0.001).

### Robustness to noisy input

Test messages without accents, in lowercase and with typos. FT is the most stable system:
free-form accuracy drops by only 0.011 (0.033 for B1) and JSON validity stays at 100%.
Key-fact coverage drops by about 0.06 to 0.07 for all three systems.

## LLM-as-a-judge

Judge: qwen2.5:7b-instruct (local, temperature 0), reference-guided, 1 to 5 rubric.

| | Correctness | Completeness | Tone | Next step | Mean |
|---|---|---|---|---|---|
| B0 | 3.00 | 2.51 | 3.49 | 1.58 | 2.64 |
| B1 | **3.24** | 2.77 | **3.76** | 1.84 | 2.90 |
| FT | 3.18 | **2.82** | 3.71 | **2.01** | **2.93** |

- **Pairwise FT vs B1** (both orders): FT wins 23, B1 wins 32, 35 ties. The two orders agree on 63% of pairs
  and there is no position preference (0.50).
- **Rubric differences:** none is significant (Wilcoxon B1 vs FT p = 0.93).

## Blind human evaluation

30 stratified items x 3 systems, system identity hidden, single rater.

| Human (1 to 5) | Correctness | Completeness | Tone | Next step | Mean |
|---|---|---|---|---|---|
| B0 | 2.37 | 1.87 | 2.87 | 2.17 | 2.32 |
| B1 | 2.63 | 2.53 | 3.50 | 2.50 | 2.79 |
| FT | **3.03** | **2.83** | **3.83** | **2.80** | **3.13** |

Paired tests on the per-item mean (Wilcoxon):
- **B0 to FT:** +0.81, p = 0.004, the only significant difference.
- **B1 to FT:** +0.33; FT is better on 18 items and B1 on 10, p = 0.14.
- **B0 to B1:** +0.48, p = 0.09.

### Judge-human agreement (90 pairs)

| Criterion | Spearman rho | Quadratic-weighted kappa | Mean absolute difference |
|---|---|---|---|
| Correctness | 0.72 | 0.69 | 0.70 |
| Completeness | 0.76 | 0.76 | 0.63 |
| Tone | 0.33 | 0.32 | 0.79 |
| Next step | 0.62 | 0.52 | 0.94 |

The judge is reliable for correctness and completeness, weak for tone and harsher on next step.
Humans rank FT > B1 > B0, in line with the reference-based metrics, while the judge ties FT and B1
on the same items (2.83 each). The most likely cause is a length bias in the judge: B1 replies average
24 words against 20 for FT.

## Summary

**Strengths of FT**
- Always well-formed output and the best classification scores.
- More correct facts from the knowledge base and no invented numbers.
- Consistent European Portuguese, shorter and faster replies.
- Most stable under noisy input.

**Limitations**
- Classification is not significantly better than few-shot prompting at n = 90.
- Key-fact coverage is still low for Complaint (0.17) and Technical fault (0.28).
- Prompt injection is still possible (1 of 15 probes).
- Human ratings come from a single rater on 30 items.

Raw outputs: `results/metrics.json`, `results/analysis.json`, `results/human_eval.json`.
