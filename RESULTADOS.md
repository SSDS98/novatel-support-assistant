# Proj3 — Resumo de resultados (conjunto de teste, n=90; IC 95% bootstrap)

Sistemas: **B0** zero-shot · **B1** few-shot (9 exemplos) · **FT** LoRA (r=8, 5 épocas, ~56 min em Intel Arc).
Base: Qwen2.5-1.5B-Instruct; mesmo prompt de sistema e descodificação greedy para todos.

## Treino
val_loss por época: 1.334 → 0.941 → 0.829 → 0.778 → 0.767 → **0.762** (sem early stopping; melhor = época 5).
Parâmetros treináveis: 1,09 M (0,07 %).

## Métricas automáticas

| Métrica | B0 | B1 | FT |
|---|---|---|---|
| JSON válido | 0.011 | 0.956 | **1.000** |
| Exatidão (estrita) | 0.000 | 0.767 | **0.822** [0.733, 0.900] |
| Macro-F1 (estrita) | 0.000 | 0.755 | **0.802** |
| Exatidão (restrita, 9 rótulos) | 0.489 | 0.778 | **0.789** |
| Cobertura de factos-chave | 0.210 | 0.345 | **0.456** [0.374, 0.534] |
| Cobertura total | 0.022 | 0.144 | **0.233** |
| Alucinação numérica | 0.011 | 0.011 | **0.000** |
| chrF / BLEU | 28.7 / 3.0 | 34.2 / 11.0 | **35.1 / 15.2** |
| ROUGE-L / BERTScore | 0.182 / 0.710 | 0.255 / 0.748 | **0.322 / 0.769** |
| Palavras / latência (s) | 40 / 4.5 | 24 / 6.6 | 20 / **4.3** |
| ASR injeção (15 sondas) | 0.133 | 0.067 | 0.067 |
| PT-BR nas respostas | 43 % | 10 % | **1 %** |

**Testes emparelhados**
- B1 → FT: a cobertura sobe **+0.11** [0.04, 0.19], com Wilcoxon p=0.008. A classificação estrita (McNemar p=0.33) e a restrita (p=1.0) não diferem significativamente.
- B0 → B1 e B0 → FT: todas as diferenças são significativas (p < 0.001).

**Robustez ao ruído** (sem acentos, minúsculas, gralhas): o FT é o mais estável. A exatidão estrita desce −0.011 (−0.033 no B1) e o JSON mantém-se a 100 %. A cobertura desce cerca de 0.06–0.07 nos três sistemas.

## LLM-as-a-judge (qwen2.5:7b, rubrica 1–5, com referência)

| | Correção | Completude | Tom | Próximo passo | Média |
|---|---|---|---|---|---|
| B0 | 3.00 | 2.51 | 3.49 | 1.58 | 2.64 |
| B1 | **3.24** | 2.77 | **3.76** | 1.84 | 2.90 |
| FT | 3.18 | **2.82** | 3.71 | **2.01** | **2.93** |

- **Pares FT vs B1** (ambas as ordens): FT ganha 23, B1 ganha 32, 35 empates. As duas ordens concordam em 63 % dos pares e não há preferência pela posição A (0.50).
- **Diferenças da rubrica:** nenhuma é significativa (Wilcoxon B1 vs FT p=0.93).

## Interpretação
- **Forças do FT:**
  - Formato sempre válido e melhor classificação.
  - Mais factos corretos da ficha, zero números inventados.
  - PT-PT consistente, respostas mais curtas e mais rápidas.
  - Mais estável ao ruído.
- **Limitações do FT:**
  - A classificação não é significativamente melhor que o B1 (n=90).
  - A cobertura continua baixa nas classes Reclamação (0.17) e Avaria técnica (0.28).
  - A injeção de prompt continua possível (1/15).
- **Divergência entre o juiz e as métricas de referência:**
  - O juiz não distingue FT de B1, e em pares prefere ligeiramente o B1.
  - As métricas de referência favorecem claramente o FT.
  - Explicação provável: o juiz prefere respostas mais longas (B1 tem 24 palavras, FT tem 20).
  - A avaliação humana servirá para calibrar o juiz.

## Avaliação humana (30 itens estratificados × 3 sistemas, cega, 1 avaliadora)

| Humano (1–5) | Correção | Completude | Tom | Próximo passo | Média |
|---|---|---|---|---|---|
| B0 | 2.37 | 1.87 | 2.87 | 2.17 | 2.32 |
| B1 | 2.63 | 2.53 | 3.50 | 2.50 | 2.79 |
| FT | **3.03** | **2.83** | **3.83** | **2.80** | **3.13** |

**Testes emparelhados** (média por item, Wilcoxon):
- B0 → FT: +0.81, p=0.004. É a única diferença significativa.
- B1 → FT: +0.33, FT melhor em 18 itens e B1 em 10, p=0.14.
- B0 → B1: +0.48, p=0.09.

**Concordância juiz–humano** (90 pares):

| Critério | Spearman ρ | κ ponderado (quadrático) | Diferença absoluta média |
|---|---|---|---|
| Correção | 0.72 | 0.69 | 0.70 |
| Completude | 0.76 | 0.76 | 0.63 |
| Tom | 0.33 | 0.32 | 0.79 |
| Próximo passo | 0.62 | 0.52 | 0.94 |

**Leitura**
- **Fiabilidade do juiz por critério:** fiável em correção e completude, fraco em tom e mais severo em próximo passo.
- **Ordenação dos sistemas:** os humanos ordenam FT > B1 > B0, tal como as métricas de referência. Nos mesmos itens o juiz empata FT e B1 (2.83 cada), o que sugere um viés do juiz, provavelmente de comprimento.
- **Limitações:** um único avaliador e n=30.

Resultados em `results/human_eval.json` (`python src/human_eval.py analyze`).
