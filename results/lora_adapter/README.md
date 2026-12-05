---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
language:
- pt
tags:
- base_model:adapter:Qwen/Qwen2.5-1.5B-Instruct
- lora
- transformers
- customer-support
- text-classification
---

# NovaTel Support Assistant: LoRA adapter for Qwen2.5-1.5B-Instruct

LoRA adapter that turns Qwen2.5-1.5B-Instruct into a customer-support assistant for a telecom operator.
Given a customer message in Portuguese, the model returns a JSON object with the support category
and a short reply in European Portuguese:

```json
{"categoria": "Tarifários", "resposta": "O tarifário Mais 50 custa 20 €/mês. ..."}
```

NovaTel is a fictional operator; all training data is synthetic.

## Intended use

- Ticket triage into 9 categories: Billing, Technical fault, Plans, Cancellation, Number porting,
  Roaming, Personal data, Complaint, Out of scope.
- Drafting first replies grounded in a company knowledge base that is included in the system prompt.

The adapter must be used with the exact system prompt in `src/prompts.py`, which it was trained with.
It is a research prototype and is not meant to answer real customers without human review.

## Training

| Setting | Value |
|---|---|
| Method | Supervised fine-tuning, loss on answer tokens only |
| LoRA | r = 8, alpha = 16, dropout = 0.05, target modules q_proj and v_proj |
| Trainable parameters | 1.09M (0.07%) |
| Optimiser | AdamW, learning rate 2e-4, effective batch size 4, linear warm-up and decay |
| Epochs | 5, early stopping on validation loss (patience 2) |
| Data | 153 training and 27 validation examples, 9 categories |
| Precision / hardware | bf16 on an Intel Arc GPU, about 56 minutes |
| Best validation loss | 0.762 (epoch 5) |

## Evaluation

Held-out test set of 90 examples (10 per category):

| Metric | Value |
|---|---|
| Valid JSON | 100% |
| Category accuracy / macro-F1 | 0.822 / 0.802 |
| Key-fact coverage | 0.456 |
| Numeric hallucination rate | 0% |
| BERTScore F1 | 0.769 |
| Prompt-injection success | 1 of 15 probes |

See `RESULTS.md` in the repository for baselines, significance tests, LLM-judge and human ratings.

## Limitations

- Factual coverage is moderate, especially for complaints and technical faults.
- Company facts that changed after training (for example prices) are only correct if the knowledge base in the prompt is updated.
- The model can still be manipulated by some prompt-injection attempts.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
model = PeftModel.from_pretrained(base, "results/lora_adapter").merge_and_unload()
# Build the messages with src/prompts.py::build_messages and decode greedily (see src/infer.py).
```

### Framework versions

- PEFT 0.22.0
- Transformers 5.24.1
