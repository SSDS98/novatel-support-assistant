"""Interactive console for the assistant (FT = base model + LoRA adapter).

usage:
  python chat.py                                   # interactive session (FT); type 'exit' to quit
  python chat.py --system b0                       # base model without fine-tuning, for comparison
  python chat.py --request "Estou sem internet desde ontem"   # single request
"""
import argparse
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # use the cached base model; set HF_HUB_OFFLINE=0 on first run

from common import CATEGORY_EN, RESULTS  # noqa: E402
from infer import generate, load_model, parse_output  # noqa: E402
from prompts import build_messages, few_shot_demos  # noqa: E402


def answer(tok, model, dev, request, demos):
    raw, dt, _, _ = generate(tok, model, dev, build_messages(request, demos))
    cat, resp, ok = parse_output(raw)
    label = f"{cat} ({CATEGORY_EN[cat]})" if cat else None
    print(f"\n[category] {label}   [valid JSON] {ok}   [{dt:.1f}s]")
    print(f"[response] {resp}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ft", choices=["b0", "b1", "ft"])
    ap.add_argument("--request", default=None)
    args = ap.parse_args()

    adapter = str(RESULTS / "lora_adapter") if args.system == "ft" else None
    demos = few_shot_demos() if args.system == "b1" else None
    print(f"Loading model ({args.system})...")
    tok, model, dev = load_model(adapter)
    print(f"Ready on {dev}.")

    if args.request:
        answer(tok, model, dev, args.request, demos)
        return
    while True:
        try:
            request = input("Customer> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if request.lower() in {"exit", "quit", "sair"}:
            break
        if request:
            answer(tok, model, dev, request, demos)


if __name__ == "__main__":
    main()
