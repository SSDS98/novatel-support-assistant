"""Testar o modelo à mão (FT = base + adaptador LoRA do Proj3).

usage:
  python chat.py                       # modo interativo (FT); escreva 'sair' para terminar
  python chat.py --system b0           # modelo base sem ajuste, para comparar
  python chat.py --pedido "Estou sem internet desde ontem"   # uma só pergunta
"""
import argparse
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # o modelo já está em cache: não tentar contactar o Hub

from common import RESULTS
from infer import generate, load_model, parse_output
from prompts import build_messages, few_shot_demos


def responder(tok, model, dev, pedido, demos):
    raw, dt, _, _ = generate(tok, model, dev, build_messages(pedido, demos))
    cat, resp, ok = parse_output(raw)
    print(f"\n[categoria] {cat}   [JSON válido] {ok}   [{dt:.1f}s]")
    print(f"[resposta]  {resp}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ft", choices=["b0", "b1", "ft"])
    ap.add_argument("--pedido", default=None)
    args = ap.parse_args()

    adapter = str(RESULTS / "lora_adapter") if args.system == "ft" else None
    demos = few_shot_demos() if args.system == "b1" else None
    print(f"A carregar o modelo ({args.system})...")
    tok, model, dev = load_model(adapter)
    print(f"Pronto em {dev}.")

    if args.pedido:
        responder(tok, model, dev, args.pedido, demos)
        return
    while True:
        try:
            pedido = input("Cliente> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if pedido.lower() in {"sair", "exit", "quit"}:
            break
        if pedido:
            responder(tok, model, dev, pedido, demos)


if __name__ == "__main__":
    main()
