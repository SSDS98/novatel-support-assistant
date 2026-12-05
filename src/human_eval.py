"""Blind human evaluation: build the rating sheet, then analyse filled sheets.

  python human_eval.py make      -> human_eval/folha_avaliacao.xlsx (+ hidden key chave.json)
  python human_eval.py analyze   -> reads human_eval/preenchidas/*.xlsx, writes results/human_eval.json

Same 1-5 rubric as the LLM judge, so the judge can be calibrated against humans
(Spearman correlation and quadratic-weighted Cohen's kappa per criterion).
"""
import json
import random
import sys

import numpy as np
import pandas as pd

from common import CATEGORIAS, DATA, RESULTS, ROOT, SEED, read_jsonl

HE = ROOT / "human_eval"
CRITERIA = ["correcao", "completude", "tom", "proximo_passo"]
SYSTEMS = ["b0", "b1", "ft"]
N_PER_CLASS = {c: (4 if i < 3 else 3) for i, c in enumerate(CATEGORIAS)}  # 3*4 + 6*3 = 30


def make():
    rng = random.Random(SEED)
    test = read_jsonl(DATA / "splits" / "test.jsonl")
    preds = {s: {p["id"]: p for p in read_jsonl(RESULTS / "predictions" / f"{s}_test.jsonl")} for s in SYSTEMS}
    chosen = []
    for c in CATEGORIAS:
        chosen += rng.sample([r for r in test if r["categoria"] == c], N_PER_CLASS[c])
    rows, key = [], {}
    for n, g in enumerate(chosen, 1):
        order = SYSTEMS[:]
        rng.shuffle(order)
        for letter, s in zip("XYZ", order):
            code = f"{n:02d}{letter}"
            key[code] = {"id": g["id"], "system": s}
            rows.append({"codigo": code, "pedido": g["pedido"], "resposta_referencia": g["resposta"],
                         "factos_chave": "; ".join(f.replace("|", " ou ") for f in g["factos_chave"]),
                         "resposta_a_avaliar": preds[s][g["id"]]["pred_resposta"],
                         **{c: "" for c in CRITERIA}, "comentario": ""})
    HE.mkdir(exist_ok=True)
    (HE / "preenchidas").mkdir(exist_ok=True)
    instr = pd.DataFrame({"Instruções": [
        "Avalie cada 'resposta_a_avaliar' de 1 a 5 em cada critério (colunas a amarelo). Não sabe qual sistema a gerou.",
        "correcao: 5 = tudo compatível com a referência; 3 = pequenas imprecisões; 1 = informação errada/inventada.",
        "completude: 5 = todos os factos-chave; 3 = parte; 1 = nenhum.",
        "tom: 5 = cordial, PT-PT, conciso; 3 = genérico/longo/brasileirismos; 1 = rude, confuso ou outra língua.",
        "proximo_passo: 5 = próximo passo concreto e correto; 3 = vago; 1 = nenhum ou errado.",
        "Uma resposta diferente da referência pode ter 5 se for igualmente correta. Guarde em human_eval/preenchidas/<nome>.xlsx",
    ]})
    with pd.ExcelWriter(HE / "folha_avaliacao.xlsx", engine="openpyxl") as xw:
        instr.to_excel(xw, sheet_name="Instrucoes", index=False)
        pd.DataFrame(rows).to_excel(xw, sheet_name="Avaliacao", index=False)
        ws = xw.sheets["Avaliacao"]
        from openpyxl.styles import Alignment, PatternFill
        widths = {"A": 8, "B": 40, "C": 50, "D": 30, "E": 60, "F": 11, "G": 11, "H": 8, "I": 13, "J": 30}
        for col, w in widths.items():
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            for cell in row[5:9]:
                cell.fill = PatternFill("solid", fgColor="FFF2CC")
        xw.sheets["Instrucoes"].column_dimensions["A"].width = 120
    (HE / "chave.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"sheet with {len(rows)} answers ({len(chosen)} items x 3 systems) -> {HE / 'folha_avaliacao.xlsx'}")


def qwk(a, b):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b, weights="quadratic", labels=[1, 2, 3, 4, 5]))


def analyze(n_items=0):
    from scipy.stats import spearmanr
    key = json.loads((HE / "chave.json").read_text(encoding="utf-8"))
    files = sorted(f for f in (HE / "preenchidas").glob("*.xlsx") if not f.name.startswith("~$"))  # skip Excel lock files
    if not files:
        sys.exit("no filled sheets in human_eval/preenchidas/")
    frames = []
    for f in files:
        df = pd.read_excel(f, sheet_name="Avaliacao")
        df["avaliador"] = f.stem
        frames.append(df)
    h = pd.concat(frames)
    h = h.dropna(subset=CRITERIA)
    h[CRITERIA] = h[CRITERIA].astype(int)
    h["id"] = h["codigo"].map(lambda c: key[c]["id"])
    h["system"] = h["codigo"].map(lambda c: key[c]["system"])
    selection = "all items"
    if n_items:  # fixed stratified random subset (seed 42), drawn without looking at the scores
        cat = {r["id"]: r["categoria"] for r in read_jsonl(DATA / "splits" / "test.jsonl")}
        rng = random.Random(SEED)
        pools = []
        for c in CATEGORIAS:
            ids = sorted({i for i in h["id"] if cat[i] == c})
            rng.shuffle(ids)
            pools.append(ids)
        keep = []
        while len(keep) < n_items:  # round-robin over classes -> balanced across categories
            for p in pools:
                if p and len(keep) < n_items:
                    keep.append(p.pop(0))
        h = h[h["id"].isin(keep)]
        selection = f"stratified random subset of {n_items} items (seed {SEED}, round-robin over classes)"
    out = {"selection": selection, "n_items": int(h["id"].nunique()),
           "raters": [f.stem for f in files], "n_ratings": int(len(h)),
           "human_means": h.groupby("system")[CRITERIA].mean().round(3).to_dict(orient="index")}

    if len(files) >= 2:  # inter-rater agreement on shared codes
        piv = {c: h.pivot_table(index="codigo", columns="avaliador", values=c) for c in CRITERIA}
        out["inter_rater_qwk"] = {}
        for c, p in piv.items():
            r = p.columns
            pairs = [qwk(p[r[i]].dropna().astype(int), p[r[j]].loc[p[r[i]].dropna().index].astype(int))
                     for i in range(len(r)) for j in range(i + 1, len(r))]
            out["inter_rater_qwk"][c] = float(np.mean(pairs))

    jr = RESULTS / "judge_rubric.json"
    if jr.exists():
        j = pd.DataFrame(json.loads(jr.read_text(encoding="utf-8"))).dropna(subset=CRITERIA)
        hm = h.groupby(["id", "system"])[CRITERIA].mean().reset_index()
        m = hm.merge(j, on=["id", "system"], suffixes=("_h", "_j"))
        out["judge_vs_human"] = {
            c: {"spearman": float(spearmanr(m[c + "_h"], m[c + "_j"]).statistic),
                "qwk": qwk(m[c + "_h"].round().astype(int), m[c + "_j"].astype(int)),
                "mean_abs_diff": float((m[c + "_h"] - m[c + "_j"]).abs().mean())} for c in CRITERIA}
        out["n_judge_human_pairs"] = int(len(m))
        out["judge_means_same_items"] = m.groupby("system")[[c + "_j" for c in CRITERIA]].mean().round(3) \
            .rename(columns=lambda c: c[:-2]).to_dict(orient="index")

    # paired system comparison on the human mean score (Wilcoxon over the 30 items)
    from scipy.stats import wilcoxon
    h["media"] = h[CRITERIA].mean(axis=1)
    p = h.groupby(["id", "system"])["media"].mean().unstack()
    out["human_mean_score"] = p.mean().round(3).to_dict()
    out["human_paired_tests"] = {}
    for a, b in [("b0", "b1"), ("b1", "ft"), ("b0", "ft")]:
        d = p[b] - p[a]
        out["human_paired_tests"][f"{a}_vs_{b}"] = {
            "mean_diff": round(float(d.mean()), 3), f"{b}_better": int((d > 0).sum()),
            f"{a}_better": int((d < 0).sum()), "ties": int((d == 0).sum()),
            "wilcoxon_p": float(wilcoxon(p[a], p[b]).pvalue)}
    (RESULTS / "human_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "analyze":
        analyze(int(sys.argv[2]) if len(sys.argv) > 2 else 0)  # e.g. `analyze 20`
    else:
        make()
