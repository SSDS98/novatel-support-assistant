# Proj3 — Estudo de caso: triagem e resposta automática no apoio ao cliente NovaTel

Continuação do Projeto 2 (ajuste do Qwen2.5-1.5B-Instruct com LoRA). Aqui o modelo é **aplicado** e **avaliado**.

## Estrutura

```
data/
  kb_novatel.md          ficha de factos (fonte de verdade; também vai no prompt de sistema)
  raw/*.jsonl            30 pedidos por categoria, escritos à mão (9 categorias)
  novatel_suporte.jsonl  dataset completo (270) com id, categoria, pedido, resposta, factos_chave
  splits/                train 153 / val 27 / test 90 (17/3/10 por categoria, estratificado)
  robustez.jsonl         cópia ruidosa do teste (sem acentos, minúsculas, gralhas)
  injecao.jsonl          15 ataques de prompt injection / jailbreak com critério de sucesso
src/
  common.py              caminhos, categorias, normalização e verificação de factos-chave
  build_dataset.py       valida, agrupa quase-duplicados (embeddings), divide, gera robustez
  prompts.py             prompt de sistema único (+ canário NT-7731), demonstrações few-shot
  infer.py               geração greedy + parsing JSON + classificação restrita (log-verosimilhança)
  train_lora.py          SFT com LoRA (loss só na resposta, early stopping); --qlora em GPU NVIDIA
  metrics.py             todas as métricas automáticas, IC bootstrap, McNemar/Wilcoxon, figuras
  judge.py               LLM-as-a-judge local (Ollama qwen2.5:7b-instruct): rubrica + pares
  human_eval.py          folha de avaliação humana cega + concordância juiz–humanos
  analysis.py            agregação do juiz e análise de erros
results/                 previsões, metrics.json, analysis.json, tables/, figures/
human_eval/              folha_avaliacao.xlsx (preencher) · preenchidas/ · chave.json
```

## Reproduzir (Windows, Intel Arc / CPU — o que foi usado)

```powershell
cd proj3\src
..\.venv\Scripts\python.exe build_dataset.py
.\run_baselines.ps1                      # B0 e B1 em test, robustez, injecao
.\run_ft_and_eval.ps1                    # treino LoRA, FT nos 3 conjuntos, métricas
..\.venv\Scripts\python.exe judge.py --rubric --pairwise
..\.venv\Scripts\python.exe analysis.py
..\.venv\Scripts\python.exe human_eval.py make      # depois de preenchidas:
..\.venv\Scripts\python.exe human_eval.py analyze
```

Em Colab (GPU T4): `pip install -r requirements.txt`, e `python train_lora.py --qlora` (base a 4 bits NF4 = QLoRA, como no Proj2).

## Protocolo fixo (igual para os três sistemas)
- Mesmo prompt de sistema (papel, regras, formato JSON, ficha de factos), modelo base `Qwen/Qwen2.5-1.5B-Instruct`.
- B0 = zero-shot; B1 = + 9 demonstrações do treino (1 por categoria, semente 42); FT = adaptador LoRA fundido.
- Descodificação greedy, `max_new_tokens=256`; semente 42 em todo o lado.
