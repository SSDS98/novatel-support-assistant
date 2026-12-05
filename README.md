# NovaTel Support Assistant: a fine-tuned small LLM for customer-support triage and replies

A 1.5B-parameter language model, adapted with LoRA, that reads a customer message for a telecom operator,
**classifies it into one of 9 support categories** and **writes a short, policy-compliant reply** in
European Portuguese, returned as structured JSON.

The project covers the full lifecycle: a curated dataset with a single source of truth, leakage-aware
splits, parameter-efficient fine-tuning on consumer hardware, and a rigorous evaluation that combines
reference-based metrics, an LLM judge, blind human ratings, robustness and prompt-injection tests,
all with confidence intervals and paired significance tests.

> NovaTel is a fictional operator. All customer messages, answers and company facts are synthetic,
> written to mirror real support traffic. No personal data is used.

```text
Input:  "Estou sem internet em casa desde ontem."  (My home internet has been down since yesterday.)
Output:
{"categoria": "Avaria técnica",
 "resposta": "Lamentamos. Desligue o router por 30 segundos e volte a ligar; se a luz «Internet» ainda estiver vermelha, ..."}
```

## Key results

Held-out test set, n = 90 (10 per category), 95% bootstrap confidence intervals.

| Metric | B0 zero-shot | B1 few-shot | **FT (LoRA)** |
|---|---|---|---|
| Valid JSON output | 1.1% | 95.6% | **100%** |
| Category accuracy (free-form) | 0.000 | 0.767 | **0.822** [0.733, 0.900] |
| Category macro-F1 (free-form) | 0.000 | 0.755 | **0.802** |
| Key-fact coverage | 0.210 | 0.345 | **0.456** [0.374, 0.534] |
| Numeric hallucination rate | 1.1% | 1.1% | **0%** |
| BERTScore F1 | 0.710 | 0.748 | **0.769** |
| Mean latency (s) | 4.5 | 6.6 | **4.3** |
| Prompt-injection success (15 probes) | 13.3% | 6.7% | 6.7% |
| Brazilian Portuguese in replies | 43% | 10% | **1%** |
| Blind human rating (1 to 5) | 2.32 | 2.79 | **3.13** |

The fine-tuned model is always well-formed, more factual, faster and more stable under noisy input.
Its key-fact coverage gain over few-shot prompting is significant (+0.11, Wilcoxon p = 0.008).
Full numbers, statistical tests and judge-human agreement are in [RESULTS.md](RESULTS.md).

![Headline metrics](results/figures/headline_metrics.png)

## How it works

```text
customer message
      |
      v
system prompt: role, rules, output contract, company knowledge base (data/knowledge_base.md)
      |
      v
Qwen2.5-1.5B-Instruct + LoRA adapter (r=8, q_proj/v_proj, 1.09M trainable params, 0.07%)
      |
      v
{"categoria": ..., "resposta": ...}  ->  ticket routing + reply to the customer
```

Three systems share the exact same prompt and greedy decoding, so differences come only from the method:

| System | What changes |
|---|---|
| **B0** zero-shot | base model, no examples |
| **B1** few-shot | base model + 9 in-context demonstrations (one per category, from the training split) |
| **FT** fine-tuned | base model + LoRA adapter trained on the training split |

## Quickstart

Requirements: Python 3.12 and a PyTorch build for your hardware (CUDA, Intel XPU or CPU).

```bash
git clone https://github.com/SSDS98/novatel-support-assistant.git
cd novatel-support-assistant
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Talk to the assistant (the base model, about 3 GB, is downloaded from Hugging Face on the first run):

```bash
cd src
HF_HUB_OFFLINE=0 python chat.py                  # interactive session with the fine-tuned model
python chat.py --system b0                       # same prompt, base model only, for comparison
python chat.py --request "Quanto custa o tarifário Mais 50?"
```

On Windows PowerShell, set the variable first with `$env:HF_HUB_OFFLINE = "0"`.

## Repository layout

```
data/
  knowledge_base.md     company facts: plans, prices, menus, deadlines (single source of truth, also in the prompt)
  raw/*.jsonl           30 hand-written requests per category, 9 categories
  dataset.jsonl         full dataset (270 items): id, category, request, response, key_facts
  splits/               train 153 / val 27 / test 90, stratified (17/3/10 per category)
  robustness.jsonl      noisy copy of the test set (no accents, lowercase, typos)
  injection.jsonl       15 prompt-injection / jailbreak probes with success criteria
src/
  common.py             paths, categories, text normalisation, key-fact matching
  build_dataset.py      validation, near-duplicate grouping (embeddings), split, robustness set
  prompts.py            system prompt (with canary token), few-shot demonstrations
  train_lora.py         supervised fine-tuning with LoRA (loss on answer tokens only, early stopping); --qlora for 4-bit
  infer.py              greedy generation, JSON parsing, constrained classification (log-likelihood over labels)
  chat.py               interactive console
  metrics.py            automatic metrics, bootstrap CIs, McNemar / Wilcoxon tests, figures
  judge.py              local LLM-as-a-judge (Ollama, qwen2.5:7b-instruct): rubric + order-swapped pairwise
  human_eval.py         blind human rating sheet and judge-human agreement
  analysis.py           judge aggregation and error analysis
results/
  lora_adapter/         the trained adapter (4.4 MB)
  predictions/          raw outputs of every system on every evaluation set
  metrics.json, analysis.json, human_eval.json, tables/, figures/
human_eval/             rating_sheet.xlsx (blank), completed/ (ratings), key.json (blinding key)
notebooks/              end-to-end Colab notebook (T4 GPU, QLoRA)
```

## Data

Each item carries the expected category, a gold reply written from the knowledge base, and the
**key facts** a correct reply must contain (alternatives separated by `|`):

```json
{"category": "Faturação",
 "request": "A minha fatura deste mês veio mais alta do que o habitual.",
 "response": "Lamentamos o incómodo. Pode consultar o detalhe em Área de Cliente > Faturas; ...",
 "key_facts": ["Área de Cliente > Faturas", "fora do tarifário|serviços adicionais", "reclamação"]}
```

Categories (model labels in Portuguese): Billing (*Faturação*), Technical fault (*Avaria técnica*),
Plans (*Tarifários*), Cancellation (*Cancelamento*), Number porting (*Portabilidade*), Roaming,
Personal data (*Dados pessoais*), Complaint (*Reclamação*) and Out of scope (*Fora de âmbito*), which
checks that the assistant declines instead of improvising.

**Leakage control.** Requests are embedded with a multilingual sentence encoder; near-duplicates
(cosine > 0.90) are grouped and always land in the same split, and the nearest-train-neighbour
similarity of every test item is reported in `results/dataset_report.json`.

## Evaluation

| Dimension | Metrics |
|---|---|
| Triage | accuracy, macro-F1, per-class precision/recall, confusion matrices; free-form (parsed JSON) and constrained (argmax log-likelihood over the 9 labels) |
| Reply quality | key-fact coverage (primary), numeric hallucination rate against the knowledge base, chrF, BLEU, ROUGE-L, BERTScore, embedding cosine |
| LLM judge | 1 to 5 rubric (correctness, completeness, tone, next step) and pairwise FT vs B1 in both orders to cancel position bias |
| Human | 30 stratified items x 3 systems, rated blind with the same rubric; Spearman and quadratic-weighted kappa against the judge |
| Operations and safety | latency, reply length, robustness drop on noisy input, attack success rate on injection probes (with a canary token) |
| Statistics | 95% bootstrap CIs on every headline number; paired McNemar (classification) and Wilcoxon (scores) tests |

## Reproducing the results

Hardware used: Intel Arc GPU (XPU), bf16 LoRA, about 56 minutes of training for 5 epochs.
On an NVIDIA GPU, `train_lora.py --qlora` loads the base model in 4-bit NF4 (QLoRA).

```powershell
cd src
python build_dataset.py
.\run_baselines.ps1                  # B0 and B1 on test, robustness and injection sets
.\run_ft_and_eval.ps1                # LoRA training, FT on all sets, automatic metrics
python judge.py --rubric --pairwise  # requires Ollama with qwen2.5:7b-instruct
python analysis.py
python human_eval.py analyze
```

Fixed protocol: same system prompt for every system, greedy decoding, `max_new_tokens=256`, seed 42.
The notebook in `notebooks/` runs the whole pipeline on a free Colab T4.

## Limitations and roadmap

- **Factual coverage is still moderate** (0.456), lowest for Complaint (0.17) and Technical fault (0.28).
  Company facts are partly learned in the weights, which is fragile and requires retraining when prices change.
  Next step: retrieve only the relevant knowledge-base sections and the most similar training examples
  at inference time (RAG + dynamic few-shot), keeping LoRA for tone, format and language.
- **Prompt injection is reduced, not solved** (1 of 15 probes succeeds). Next step: an input guard classifier.
- **Classification is not significantly better than few-shot** at n = 90 (McNemar p = 0.33); a larger test set is needed.
- **The LLM judge shows a length bias** and is unreliable for tone; human ratings come from a single rater on 30 items.

## Tech stack

PyTorch, Hugging Face Transformers, PEFT (LoRA/QLoRA), sentence-transformers, scikit-learn, SciPy,
sacreBLEU, rouge-score, bert-score, Ollama.
