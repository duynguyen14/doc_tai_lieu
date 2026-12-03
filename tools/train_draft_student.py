"""Fine-tune a compact Qwen3-0.6B speculative draft model aligned 1:1 with the 1.7B student.

Designed strictly for idle non-production GPUs (defaults to GPU 1; refuses GPU 0 by default)
so the live GPU 0 production stack is never disturbed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.schemas.student_extraction import (
    STUDENT_SCHEMA_VERSION,
    validate_student_target,
)
from app.services.student_model_runtime import (
    apply_student_chat_template,
    student_training_assistant_content,
)


@dataclass(frozen=True)
class DraftRecord:
    record_id: str
    user_text: str
    assistant_text: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_records(path: Path) -> list[DraftRecord]:
    records: list[DraftRecord] = []
    seen: set[str] = set()
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        rec_id = str(row.get("id") or "").strip()
        if not rec_id or rec_id in seen:
            raise ValueError(f"{path.name}:{line_no} missing or duplicate id")
        seen.add(rec_id)
        if row.get("schema_version") != STUDENT_SCHEMA_VERSION:
            raise ValueError(
                f"{path.name}:{line_no} schema_version={row.get('schema_version')!r}, "
                f"expected {STUDENT_SCHEMA_VERSION!r}"
            )
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 2:
            raise ValueError(f"{path.name}:{line_no} must have exactly 2 messages")
        if [m.get("role") for m in messages] != ["user", "assistant"]:
            raise ValueError(f"{path.name}:{line_no} roles must be user then assistant")
        user_text = str(messages[0].get("content") or "").strip()
        assistant_text = str(messages[1].get("content") or "").strip()
        if not user_text or not assistant_text:
            raise ValueError(f"{path.name}:{line_no} empty user or assistant content")
        validate_student_target(json.loads(assistant_text))
        records.append(
            DraftRecord(record_id=rec_id, user_text=user_text, assistant_text=assistant_text)
        )
    if not records:
        raise ValueError(f"Empty dataset split: {path}")
    return records


def _common_prefix_len(left: list[int], right: list[int]) -> int:
    n = 0
    for a, b in zip(left, right, strict=False):
        if a != b:
            break
        n += 1
    return n


def _normalize_ids(encoded: Any) -> list[int]:
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    while isinstance(encoded, (list, tuple)) and len(encoded) == 1 and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    return [int(x) for x in encoded]


def tokenize_draft_records(
    records: list[DraftRecord],
    *,
    tokenizer: Any,
    max_seq_len: int,
) -> list[dict[str, list[int]]]:
    items: list[dict[str, list[int]]] = []
    for rec in records:
        user_msg = {"role": "user", "content": rec.user_text}
        asst_msg = {
            "role": "assistant",
            "content": student_training_assistant_content(tokenizer, rec.assistant_text),
        }
        prompt_ids = _normalize_ids(
            apply_student_chat_template(
                tokenizer, [user_msg], tokenize=True, add_generation_prompt=True
            )
        )
        full_ids = _normalize_ids(
            apply_student_chat_template(
                tokenizer, [user_msg, asst_msg], tokenize=True, add_generation_prompt=False
            )
        )
        prefix_len = _common_prefix_len(prompt_ids, full_ids)
        if prefix_len < max(1, int(len(prompt_ids) * 0.80)):
            raise RuntimeError(f"Chat template prefix mismatch on {rec.record_id}")
        prompt = full_ids[:prefix_len]
        target = full_ids[prefix_len:]
        if not target:
            prompt = prompt_ids
            target = _normalize_ids(
                tokenizer.encode(rec.assistant_text, add_special_tokens=False)
            )
            if tokenizer.eos_token_id is not None and (
                not target or target[-1] != tokenizer.eos_token_id
            ):
                target.append(int(tokenizer.eos_token_id))
        if len(prompt) + len(target) > max_seq_len:
            raise RuntimeError(
                f"Record {rec.record_id} length {len(prompt) + len(target)} exceeds {max_seq_len}"
            )
        input_ids = prompt + target
        items.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": [-100] * len(prompt) + target,
            }
        )
    return items


def verify_tokenizer_parity(
    draft_tokenizer: Any,
    target_tokenizer: Any,
    sample_records: list[DraftRecord],
) -> None:
    if draft_tokenizer.get_vocab() != target_tokenizer.get_vocab():
        raise RuntimeError(
            "Draft and target tokenizers have different vocabularies; speculative decoding requires identical vocab!"
        )
    for rec in sample_records[:5]:
        msg = [{"role": "user", "content": rec.user_text}]
        d_ids = _normalize_ids(
            apply_student_chat_template(
                draft_tokenizer, msg, tokenize=True, add_generation_prompt=True
            )
        )
        t_ids = _normalize_ids(
            apply_student_chat_template(
                target_tokenizer, msg, tokenize=True, add_generation_prompt=True
            )
        )
        if d_ids != t_ids:
            raise RuntimeError(
                f"Draft vs target prompt token IDs mismatch on {rec.record_id}!"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--target-model-dir", type=Path, required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, default=1)
    parser.add_argument("--allow-gpu-0", action="store_true")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_gpu_guardrail(gpu_id: int, *, allow_gpu_0: bool) -> None:
    if gpu_id < 0:
        raise ValueError("gpu_id must be nonnegative")
    if gpu_id == 0 and not allow_gpu_0:
        raise ValueError(
            "Refusing GPU 0 by default because GPU 0 hosts the production stack; "
            "use an idle GPU (e.g. --gpu-id 1) or pass --allow-gpu-0 explicitly."
        )


def main() -> None:
    args = parse_args()
    validate_gpu_guardrail(args.gpu_id, allow_gpu_0=args.allow_gpu_0)

    # Pin physical GPU BEFORE importing torch so GPU 0 is completely invisible.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    train_path = args.dataset_dir / "train.jsonl"
    val_path = args.dataset_dir / "val.jsonl"
    train_records = read_records(train_path)
    val_records = read_records(val_path)

    print(
        json.dumps(
            {
                "dataset_dir": str(args.dataset_dir),
                "train_count": len(train_records),
                "val_count": len(val_records),
                "train_sha256": sha256_file(train_path),
                "val_sha256": sha256_file(val_path),
                "base_model": args.base_model,
                "gpu_id": args.gpu_id,
                "epochs": args.epochs,
                "dry_run": args.dry_run,
            }
        ),
        flush=True,
    )
    if args.dry_run:
        return

    if args.output_dir.exists():
        raise RuntimeError(f"Output directory already exists: {args.output_dir}")

    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to train the draft model")
    print(
        f"Using CUDA device 0 (physical GPU {args.gpu_id}): {torch.cuda.get_device_name(0)}",
        flush=True,
    )

    set_seed(args.seed)
    target_tokenizer = AutoTokenizer.from_pretrained(
        args.target_model_dir, local_files_only=True, trust_remote_code=False
    )
    draft_tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, local_files_only=args.offline, trust_remote_code=False
    )
    if draft_tokenizer.pad_token_id is None:
        draft_tokenizer.pad_token = draft_tokenizer.eos_token
    verify_tokenizer_parity(draft_tokenizer, target_tokenizer, train_records)
    print("Tokenizer parity verified 100% identical to 1.7B target student.", flush=True)

    train_items = tokenize_draft_records(
        train_records, tokenizer=draft_tokenizer, max_seq_len=args.max_seq_len
    )
    val_items = tokenize_draft_records(
        val_records, tokenizer=draft_tokenizer, max_seq_len=args.max_seq_len
    )

    class ListDataset(Dataset):
        def __init__(self, items: list[dict[str, list[int]]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return self._items[idx]

    pad_id = int(draft_tokenizer.pad_token_id)

    def collate(features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_id] * pad_n)
            attention_mask.append(f["attention_mask"] + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        local_files_only=args.offline,
        trust_remote_code=False,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    steps_per_epoch = max(1, len(train_items) // max(1, args.batch_size * args.grad_accum))
    warmup_steps = max(1, int(steps_per_epoch * args.epochs * 0.10))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
        seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ListDataset(train_items),
        eval_dataset=ListDataset(val_items),
        data_collator=collate,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    adapter_dir = args.output_dir / "final_adapter"
    trainer.save_model(str(adapter_dir))
    draft_tokenizer.save_pretrained(str(adapter_dir))

    merged_dir = args.output_dir / "merged_model"
    merged_model = model.merge_and_unload()
    merged_model = merged_model.to(torch.float16)
    merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
    draft_tokenizer.save_pretrained(str(merged_dir))

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model": args.base_model,
        "target_model_dir": str(args.target_model_dir),
        "dataset_dir": str(args.dataset_dir),
        "train_sha256": sha256_file(train_path),
        "val_sha256": sha256_file(val_path),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "gpu_id": args.gpu_id,
        "epochs": args.epochs,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "merged_model": str(merged_dir),
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
