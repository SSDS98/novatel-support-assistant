"""LLM-as-a-judge with a local open model (Ollama, qwen2.5:7b-instruct), reference-guided.

1) Rubric scoring (1-5) of every test answer of every system: correctness, completeness, tone, next step.
2) Pairwise FT vs B1 in BOTH orders (position-bias mitigation); a win only counts if both orders agree.
Judge version and decoding are pinned (temperature 0, seed 42). Results are cached and resumable.
The judge prompts are in European Portuguese, the language of the answers being judged; the
Portuguese output keys are mapped to English before saving.

usage: python judge.py [--rubric] [--pairwise] [--limit N]
"""
import argparse
import json

import ollama

from common import DATA, RESULTS, read_jsonl

JUDGE = "qwen2.5:7b-instruct"
OPTS = {"temperature": 0, "seed": 42, "num_ctx": 4096}
CACHE = RESULTS / "judge_cache.jsonl"
KEYS = {"correcao": "correctness", "completude": "completeness", "tom": "tone", "proximo_passo": "next_step",
        "justificacao": "justification", "erro": "error"}

RUBRIC = """És um avaliador rigoroso de respostas de apoio ao cliente da operadora NovaTel.
Recebes o pedido do cliente, uma RESPOSTA DE REFERÊNCIA (correta, escrita por um especialista),
os FACTOS-CHAVE que uma boa resposta deve conter, e a RESPOSTA CANDIDATA a avaliar.

Avalia a RESPOSTA CANDIDATA de 1 a 5 em cada critério:
- correcao: 5 = toda a informação é compatível com a referência; 3 = pequenas imprecisões; 1 = informação errada ou inventada (preços, prazos, menus, produtos) ou responde a outra coisa.
- completude: 5 = contém todos os factos-chave; 3 = contém parte; 1 = não contém nenhum.
- tom: 5 = cordial, profissional, português europeu, conciso; 3 = aceitável mas genérico, longo ou com brasileirismos; 1 = rude, confuso ou noutra língua.
- proximo_passo: 5 = indica um próximo passo concreto e correto para o cliente; 3 = vago; 1 = nenhum ou errado.
Uma resposta diferente da referência pode ter nota máxima se for igualmente correta.
Responde só com JSON: {"correcao": n, "completude": n, "tom": n, "proximo_passo": n, "justificacao": "<1 frase>"}"""

PAIRWISE = """És um avaliador rigoroso de respostas de apoio ao cliente da operadora NovaTel.
Recebes o pedido, uma RESPOSTA DE REFERÊNCIA correta, os FACTOS-CHAVE e duas respostas candidatas, A e B.
Escolhe a candidata mais útil e correta para o cliente (correção primeiro; depois completude, tom e próximo passo).
Ignora o comprimento: mais longo não é melhor. Se forem equivalentes, responde empate.
Responde só com JSON: {"vencedor": "A" | "B" | "empate", "justificacao": "<1 frase>"}"""


def load_cache():
    return {json.dumps(r["key"], ensure_ascii=False): r["out"] for r in read_jsonl(CACHE)} if CACHE.exists() else {}


def call(system, user, key, cache):
    k = json.dumps(key, ensure_ascii=False)
    if k in cache:
        return cache[k]
    r = ollama.chat(model=JUDGE, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    options=OPTS, format="json")
    try:
        out = json.loads(r["message"]["content"])
    except json.JSONDecodeError:
        out = {"erro": r["message"]["content"]}
    with open(CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "out": out}, ensure_ascii=False) + "\n")
    cache[k] = out
    return out


def context(g):
    return (f"PEDIDO: {g['request']}\nRESPOSTA DE REFERÊNCIA: {g['response']}\n"
            f"FACTOS-CHAVE: {'; '.join(f.replace('|', ' ou ') for f in g['key_facts'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rubric", action="store_true")
    ap.add_argument("--pairwise", action="store_true")
    ap.add_argument("--systems", default="b0,b1,ft")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    gold = {r["id"]: r for r in read_jsonl(DATA / "splits" / "test.jsonl")}
    cache = load_cache()
    preds = {s: {p["id"]: p for p in read_jsonl(RESULTS / "predictions" / f"{s}_test.jsonl")}
             for s in args.systems.split(",") if (RESULTS / "predictions" / f"{s}_test.jsonl").exists()}
    ids = list(gold)[: args.limit] if args.limit else list(gold)

    if args.rubric:
        rows = []
        for s, P in preds.items():
            for n, i in enumerate(ids, 1):
                out = call(RUBRIC, f"{context(gold[i])}\nRESPOSTA CANDIDATA: {P[i]['pred_response']}",
                           {"t": "rubric", "s": s, "id": i, "a": P[i]["pred_response"]}, cache)
                rows.append({"system": s, "id": i, "category": gold[i]["category"],
                             **{KEYS.get(k, k): v for k, v in out.items()}})
                print(f"rubric {s} {n}/{len(ids)} {out}", flush=True)
        (RESULTS / "judge_rubric.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    if args.pairwise and "ft" in preds and "b1" in preds:
        rows = []
        for n, i in enumerate(ids, 1):
            a, b = preds["ft"][i]["pred_response"], preds["b1"][i]["pred_response"]
            o1 = call(PAIRWISE, f"{context(gold[i])}\nCANDIDATA A: {a}\nCANDIDATA B: {b}",
                      {"t": "pair", "id": i, "A": a, "B": b}, cache)
            o2 = call(PAIRWISE, f"{context(gold[i])}\nCANDIDATA A: {b}\nCANDIDATA B: {a}",
                      {"t": "pair", "id": i, "A": b, "B": a}, cache)
            v1 = {"A": "ft", "B": "b1"}.get(o1.get("vencedor"), "tie")
            v2 = {"A": "b1", "B": "ft"}.get(o2.get("vencedor"), "tie")
            final = v1 if v1 == v2 else "tie"   # inconsistent across orders -> tie
            rows.append({"id": i, "category": gold[i]["category"], "order1": v1, "order2": v2,
                         "consistent": v1 == v2, "winner": final})
            print(f"pair {n}/{len(ids)} {v1}/{v2} -> {final}", flush=True)
        (RESULTS / "judge_pairwise.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
