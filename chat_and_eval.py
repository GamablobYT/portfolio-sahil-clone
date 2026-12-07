"""
Phase 2: Interactive DM chat simulator + Blind A/B Turing Test for your LoRA clone
(auto-detects Gemma 4 12B / Qwen3 / any base model directly from adapter_config.json!).

Usage:
    # Talk to your trained Gemma 4 12B v2 clone:
    python project_hmm/chat_and_eval.py --adapter project_hmm/outputs/gemma4_12b_sahil_v2_lora

    # Run a 15-round Blind Turing Test on unseen eval_v2.jsonl chats:
    python project_hmm/chat_and_eval.py --adapter project_hmm/outputs/gemma4_12b_sahil_v2_lora --mode turing --num-eval 15

    # Compare against un-finetuned base Gemma 4 12B:
    python project_hmm/chat_and_eval.py --base-only
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from typing import Any

# Disable transformers 5.x Hub Triton/Liger auto-kernels on Windows
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
)


DEFAULT_MODEL_ID = "google/gemma-4-12B-it"
DEFAULT_EVAL_PATH = os.path.join(os.path.dirname(__file__), "dataset_v2", "eval_v2.jsonl")
DEFAULT_SYSTEM_PROMPT = (
    "You are Sahil. Reply naturally in your own texting style. "
    "Separate rapid back-to-back messages with newlines. "
    "User messages are numbered [1], [2], etc. "
    "When a message warrants a reaction, start your reply with [react <n>: <emoji>] on its own line."
)
RE_REACT_LINE = re.compile(r"^\[react\s+(\d+):\s*(.+?)\]$")


def detect_base_model(adapter_path: str | None, fallback: str) -> str:
    """Read `base_model_name_or_path` from adapter_config.json so Gemma 4 & Qwen adapters both auto-load."""
    if adapter_path:
        cfg_path = os.path.join(adapter_path, "adapter_config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as fh:
                    base = json.load(fh).get("base_model_name_or_path")
                if isinstance(base, str) and base.strip():
                    return base.strip()
            except Exception:
                pass
    return fallback


def load_tokenizer(model_id: str, adapter_path: str | None) -> Any:
    source = adapter_path or model_id
    tok = AutoTokenizer.from_pretrained(source)
    if not getattr(tok, "chat_template", None):
        proc = AutoProcessor.from_pretrained(model_id)
        if getattr(proc, "tokenizer", None) is not None:
            tok = proc.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def render_chat(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def load_model(model_id: str, adapter_path: str | None) -> tuple[Any, Any]:
    cfg = AutoConfig.from_pretrained(model_id)
    is_multimodal = "gemma4" in cfg.model_type.lower() or hasattr(cfg, "vision_config")
    model_cls = AutoModelForImageTextToText if is_multimodal else AutoModelForCausalLM

    print(f"Loading {model_id} ({model_cls.__name__}) in 4-bit NF4 (BF16 compute)...")
    tokenizer = load_tokenizer(model_id, adapter_path)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = model_cls.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    if adapter_path:
        print(f"Attaching LoRA adapter from: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate_reply(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_new_tokens: int = 160,
) -> str:
    prompt = render_chat(tokenizer, messages)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return reply


def parse_reply(reply: str) -> tuple[list[tuple[int, str]], list[str]]:
    """Split a model reply into (reactions, chat_bubbles)."""
    reactions: list[tuple[int, str]] = []
    bubbles: list[str] = []
    in_header = True
    for raw_line in reply.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if in_header:
            m = RE_REACT_LINE.match(line)
            if m:
                reactions.append((int(m.group(1)), m.group(2)))
                continue
            in_header = False
        bubbles.append(line)
    return reactions, bubbles


def format_reply_block(reply: str) -> str:
    reactions, bubbles = parse_reply(reply)
    lines: list[str] = []
    for idx, emoji in reactions:
        lines.append(f"  ↳ reacted {emoji} to [{idx}]")
    for b in bubbles:
        lines.append(f"  {b}")
    return "\n".join(lines) if lines else "  (empty)"


def run_chat(model: Any, tokenizer: Any, temperature: float, top_p: float) -> None:
    history: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    print("\n=== Interactive Clone Chat ===")
    print("Tip: Separate multiple bubbles with `||` (e.g. `yo||check this out`).")
    print("Commands: /reset to clear chat, /quit to exit.\n")

    while True:
        try:
            raw = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw:
            continue
        if raw.lower() in {"/quit", "/exit"}:
            break
        if raw.lower() == "/reset":
            history = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
            print("--- Chat reset ---\n")
            continue

        user_bubbles = [b.strip() for b in raw.split("||") if b.strip()]
        numbered = "\n".join(f"[{i}] {b}" for i, b in enumerate(user_bubbles, 1))
        history.append({"role": "user", "content": numbered})

        reply = generate_reply(model, tokenizer, history, temperature=temperature, top_p=top_p)
        history.append({"role": "assistant", "content": reply})

        reactions, bubbles = parse_reply(reply)
        for idx, emoji in reactions:
            print(f"  [Sahil reacted {emoji} to bubble #{idx}]")
        for i, bubble in enumerate(bubbles):
            if i > 0:
                time.sleep(0.35)
            print(f"Sahil > {bubble}")
        print()


def run_turing_test(
    model: Any,
    tokenizer: Any,
    eval_path: str,
    num_eval: int,
    temperature: float,
    top_p: float,
    seed: int,
    include_synthetic: bool = False,
) -> None:
    with open(eval_path, "r", encoding="utf-8") as fh:
        all_sessions = [json.loads(line)["messages"] for line in fh if line.strip()]

    if include_synthetic:
        sessions = all_sessions
    else:
        sessions = [m for m in all_sessions if "<context>" not in (m[0].get("content") or "")]
        skipped = len(all_sessions) - len(sessions)
        if skipped:
            print(f"(Filtered out {skipped} synthetic portfolio eval rows — grading REAL chats only.)")

    rng = random.Random(seed)
    sample = rng.sample(sessions, min(num_eval, len(sessions)))

    fooled = 0
    correct = 0

    print(f"\n=== Blind Turing Test ({len(sample)} held-out sessions) ===")
    print("Read the chat context, then guess whether Option A or Option B is the REAL you!\n")

    for i, msgs in enumerate(sample, 1):
        context = msgs[:-1]
        real_reply = msgs[-1]["content"]
        clone_reply = generate_reply(model, tokenizer, context, temperature=temperature, top_p=top_p)

        real_is_a = rng.choice([True, False])
        opt_a = real_reply if real_is_a else clone_reply
        opt_b = clone_reply if real_is_a else real_reply

        print(f"================ Round {i}/{len(sample)} ================")
        for m in context[1:]:
            who = "THEM" if m["role"] == "user" else " YOU"
            indented = m["content"].replace("\n", "\n      ")
            print(f"{who}: {indented}")
        print("\nOption A:")
        print(format_reply_block(opt_a))
        print("\nOption B:")
        print(format_reply_block(opt_b))

        while True:
            guess = input("\nWhich one is the REAL you? (a/b/q to quit): ").strip().lower()
            if guess in {"a", "b", "q"}:
                break
        if guess == "q":
            break

        picked_real = (guess == "a" and real_is_a) or (guess == "b" and not real_is_a)
        if picked_real:
            correct += 1
            print("-> Correct! You spotted yourself.\n")
        else:
            fooled += 1
            print("-> FOOLED! You picked the clone.\n")

    total = correct + fooled
    if total > 0:
        print("=== Final Turing Test Score ===")
        print(f"Rounds completed: {total}")
        print(f"Clone fooled you: {fooled}/{total} ({fooled / total * 100:.1f}%)  (50% = indistinguishable!)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with or Turing-test your Gemma 4 / Qwen LoRA clone.")
    parser.add_argument("--model-id", default=None, help="Base model ID (auto-detected from adapter_config.json if omitted).")
    parser.add_argument("--adapter", default=None, help="Path to saved LoRA adapter folder.")
    parser.add_argument("--base-only", action="store_true", help="Run base model without an adapter.")
    parser.add_argument("--mode", choices=["chat", "turing"], default="chat")
    parser.add_argument("--eval-path", default=DEFAULT_EVAL_PATH)
    parser.add_argument("--num-eval", type=int, default=15)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-synthetic", action="store_true", help="Include synthetic <context> rows in Turing test.")
    args = parser.parse_args()

    if not args.base_only and not args.adapter:
        raise ValueError("Pass --adapter <path> or --base-only.")

    resolved_model_id = args.model_id or detect_base_model(None if args.base_only else args.adapter, DEFAULT_MODEL_ID)
    model, tokenizer = load_model(resolved_model_id, None if args.base_only else args.adapter)
    if args.mode == "chat":
        run_chat(model, tokenizer, args.temperature, args.top_p)
    else:
        run_turing_test(
            model,
            tokenizer,
            args.eval_path,
            args.num_eval,
            args.temperature,
            args.top_p,
            args.seed,
            include_synthetic=args.include_synthetic,
        )


if __name__ == "__main__":
    main()
