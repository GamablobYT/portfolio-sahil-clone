"""
Phase 2 (Local): QLoRA fine-tuning of `google/gemma-4-12B-it` (or any HF chat model)
on an RTX 5070 Ti (16 GB VRAM).

Key engineering choices built into this script:
1. 4-bit NF4 QLoRA + BF16 compute: Fits Gemma 4 12B (~8 GB quantized weights) + LoRA +
   activations comfortably in 16 GB VRAM with gradient checkpointing (`batch_size=1, grad_accum=16`).
2. Universal multimodal/text loader: Automatically selects `AutoModelForImageTextToText`
   for Gemma 4 / multimodal checkpoints and `AutoModelForCausalLM` for text-only models.
3. Model-agnostic assistant-only loss masking (`enable_thinking=False`): Computes exact
   assistant reply token spans via `apply_chat_template`, masking system prompts, user turns,
   role headers, and empty thought stubs to `-100`. Works on Gemma 4, Qwen 3/3.5, and Llama.
4. v2 dataset & anti-memorization defaults: Auto-loads `dataset_v2/train_v2.jsonl` +
   `eval_v2.jsonl`, trains `1.5` epochs with `lora_dropout=0.10`, `weight_decay=0.02`, and
   restores the lowest `eval_loss` checkpoint automatically.

Quickstart (Windows + uv + RTX 5070 Ti):
    .\\project_hmm\\.venv\\Scripts\\Activate.ps1

    # Optional: if google/gemma-4-12B-it is gated on Hugging Face:
    #   huggingface-cli login

    # 1) 60-second end-to-end sanity check (64 examples, 10 steps):
    python project_hmm/train_local_5070ti.py --smoke-test

    # 2) Full 1.5-epoch v2 QLoRA run on RTX 5070 Ti:
    python project_hmm/train_local_5070ti.py
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

# Disable transformers 5.x Hub Triton/Liger auto-kernels on Windows (requires Linux Triton)
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


DEFAULT_MODEL_ID = "google/gemma-4-12B-it"
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "dataset_v2")
DEFAULT_OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "gemma4_12b_sahil_v2_qlora")


def load_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def resolve_split_paths(data_dir: str) -> tuple[str, str]:
    train_v2 = os.path.join(data_dir, "train_v2.jsonl")
    eval_v2 = os.path.join(data_dir, "eval_v2.jsonl")
    if os.path.isfile(train_v2) and os.path.isfile(eval_v2):
        return train_v2, eval_v2
    return os.path.join(data_dir, "train.jsonl"), os.path.join(data_dir, "eval.jsonl")


def load_tokenizer(model_id: str) -> Any:
    tok = AutoTokenizer.from_pretrained(model_id)
    if not getattr(tok, "chat_template", None):
        proc = AutoProcessor.from_pretrained(model_id)
        if getattr(proc, "tokenizer", None) is not None:
            tok = proc.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def render_chat(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def find_subsequence(seq: list[int], sub: list[int], start: int = 0) -> int:
    n, m = len(seq), len(sub)
    for i in range(start, n - m + 1):
        if seq[i : i + m] == sub:
            return i
    return -1


def tokenize_with_assistant_mask(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_seq_len: int,
) -> dict[str, list[int]]:
    """Format messages with enable_thinking=False and mask all non-assistant tokens to -100.

    Handles Gemma 4's exact `<|turn>model\\n<|channel>thought\\n<channel|>` train/inference
    parity (so the first 4 tokens / `[react <n>: ...]` are never clipped!) as well as Qwen3/ChatML.
    """
    full_text = render_chat(tokenizer, messages, add_generation_prompt=False)

    if "<|turn>model\n" in full_text:
        thought_stub = "<|channel>thought\n<channel|>"
        if f"<|turn>model\n{thought_stub}" not in full_text:
            full_text = full_text.replace("<|turn>model\n", f"<|turn>model\n{thought_stub}")
        header_ids = tokenizer.encode(f"<|turn>model\n{thought_stub}", add_special_tokens=False)
        end_id = tokenizer.convert_tokens_to_ids("<turn|>")
        skip_ids: list[int] = []
    else:
        header_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        skip_ids = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)

    if end_id is None or end_id == tokenizer.unk_token_id:
        end_id = tokenizer.eos_token_id

    full_ids: list[int] = tokenizer(full_text, add_special_tokens=False)["input_ids"][:max_seq_len]
    labels = [-100] * len(full_ids)

    cursor = 0
    while cursor < len(full_ids):
        pos = find_subsequence(full_ids, header_ids, cursor)
        if pos == -1:
            break
        start = pos + len(header_ids)
        if skip_ids and full_ids[start : start + len(skip_ids)] == skip_ids:
            start += len(skip_ids)
        try:
            end_pos = full_ids.index(end_id, start)
            for idx in range(start, end_pos + 1):
                labels[idx] = full_ids[idx]
            cursor = end_pos + 1
        except ValueError:
            for idx in range(start, len(full_ids)):
                labels[idx] = full_ids[idx]
            break

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


class CausalLMChatCollator:
    """Dynamic-padding collator that pads input_ids with pad_token_id and labels with -100."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        max_len = ((max_len + 7) // 8) * 8

        batch_input_ids = []
        batch_attention = []
        batch_labels = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def load_base_model_4bit(model_id: str) -> Any:
    cfg = AutoConfig.from_pretrained(model_id)
    is_multimodal = "gemma4" in cfg.model_type.lower() or hasattr(cfg, "vision_config")
    model_cls = AutoModelForImageTextToText if is_multimodal else AutoModelForCausalLM

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print(f"Loading {model_id} ({model_cls.__name__}) in 4-bit NF4 with BF16 compute...")
    model = model_cls.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Gemma 4 12B (or Qwen) QLoRA locally on RTX 5070 Ti.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--epochs", type=float, default=1.5)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--batch-size", type=int, default=1, help="Use 1 for 12B on 16GB VRAM (2 for 8B).")
    parser.add_argument("--grad-accum", type=int, default=16, help="Effective batch size = batch_size * grad_accum (16).")
    parser.add_argument("--smoke-test", action="store_true", help="Quick 64-example / 10-step sanity test.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected! Make sure you installed PyTorch with cu128.")

    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA: {torch.version.cuda} | PyTorch: {torch.__version__}")

    train_path, eval_path = resolve_split_paths(args.data_dir)
    train_raw = load_jsonl(train_path)
    eval_raw = load_jsonl(eval_path)
    if args.smoke_test:
        train_raw = train_raw[:64]
        eval_raw = eval_raw[:16]
        args.out_dir = args.out_dir + "_smoke"
        print("[SMOKE TEST MODE] Using 64 train / 16 eval examples for 10 steps.")

    print(f"Dataset: {train_path} ({len(train_raw):,}) | {eval_path} ({len(eval_raw):,})")
    print(f"Loading tokenizer for {args.model_id}...")
    tokenizer = load_tokenizer(args.model_id)

    print("Tokenizing with model-agnostic assistant-only loss mask (enable_thinking=False)...")
    train_tok = [tokenize_with_assistant_mask(ex["messages"], tokenizer, args.max_seq_len) for ex in train_raw]
    eval_tok = [tokenize_with_assistant_mask(ex["messages"], tokenizer, args.max_seq_len) for ex in eval_raw]

    sample0 = train_tok[0]
    unmasked_ids = [t for t, l in zip(sample0["input_ids"], sample0["labels"]) if l != -100]
    total_tokens = len(sample0["input_ids"])
    pct = len(unmasked_ids) / max(1, total_tokens) * 100
    print(f"Mask check (sample #0): {len(unmasked_ids)}/{total_tokens} tokens unmasked ({pct:.1f}% — your replies only)")
    if not unmasked_ids:
        raise RuntimeError("Assistant loss masking found 0 unmasked tokens! Check chat template.")
    # Hard self-test: verify the very first assistant turn wasn't clipped by a template mismatch!
    first_asst = next(m["content"] for m in train_raw[0]["messages"] if m["role"] == "assistant")
    first_span_ids = []
    for tid, lbl in zip(sample0["input_ids"], sample0["labels"]):
        if lbl != -100:
            first_span_ids.append(tid)
        elif first_span_ids:
            break
    decoded_first = tokenizer.decode(first_span_ids, skip_special_tokens=True).strip()
    assert decoded_first.startswith(first_asst[:12].strip()), (
        f"Mask clipped start of reply! Expected prefix {first_asst[:20]!r}, got {decoded_first[:30]!r}"
    )

    train_ds = Dataset.from_list(train_tok)
    eval_ds = Dataset.from_list(eval_tok)

    model = load_base_model_4bit(args.model_id)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    has_lang_prefix = any("language_model" in name for name, _ in model.named_modules())
    target_modules: Any = (
        r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
        if has_lang_prefix
        else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        max_steps=10 if args.smoke_test else -1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=2 if args.smoke_test else 30,
        weight_decay=0.02,
        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5 if args.smoke_test else 20,
        eval_strategy="steps",
        eval_steps=10 if args.smoke_test else 50,
        save_strategy="steps",
        save_steps=10 if args.smoke_test else 50,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=CausalLMChatCollator(tokenizer.pad_token_id),
    )

    print("\nStarting QLoRA training...")
    trainer.train()

    final_dir = os.path.join(args.out_dir, "final_adapter")
    os.makedirs(final_dir, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\nDone! Saved best LoRA adapter to: {final_dir}")
    print(f'Test it interactively with:\n  python project_hmm/chat_and_eval.py --adapter "{final_dir}"')


if __name__ == "__main__":
    main()
