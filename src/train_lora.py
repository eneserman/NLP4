"""Train a LoRA adapter on the frozen NLLB model with the cleaned Dari-Pashto pairs.

Usage: python -m src.train_lora
The base weights stay frozen. The epoch with the best dev chrF++ is saved to
models/lora_adapter, with the training log next to it. The test set is not read.
"""

from __future__ import annotations

import math
import random
import time

import torch
import transformers
from peft import LoraConfig, TaskType, get_peft_model
from sacrebleu.metrics import CHRF
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.models.m2m_100.modeling_m2m_100 import shift_tokens_right

from src.common import ROOT, SPLITS, load_config, read_jsonl, write_json
from src.runs import DIRECTION_LANGUAGES
from src.textnorm import normalize_for_scoring

OUTPUT = ROOT / "models" / "lora_adapter"
LOSS_CHUNK = 128
MODEL_CARD = """---
base_model: facebook/nllb-200-distilled-600M
library_name: peft
license: cc-by-nc-4.0
---

# LoRA adapter for Dari-Pashto translation

Adapter on the frozen `facebook/nllb-200-distilled-600M`, trained in both directions
on the cleaned pairs in `data/splits/train.jsonl.gz` with `python -m src.train_lora`.
Settings and dev scores per epoch are in `training_log.json`; the saved weights are
those of the best epoch on dev. Non-commercial use, like the base model.
"""


def encode_pairs(tokenizer, rows: list[dict], max_length: int) -> list[dict]:
    """Every pair is used once per direction."""
    examples = []
    for source, target in DIRECTION_LANGUAGES.values():
        tokenizer.src_lang, tokenizer.tgt_lang = source, target
        encoded = tokenizer(
            [r[source] for r in rows], text_target=[r[target] for r in rows],
            truncation=True, max_length=max_length,
        )
        examples.extend(
            {"input_ids": i, "labels": label} for i, label in zip(encoded["input_ids"], encoded["labels"])
        )
    return examples


def collate(pad_id: int):
    def pad(sequences: list[list[int]], value: int) -> torch.Tensor:
        width = max(len(s) for s in sequences)
        return torch.tensor([s + [value] * (width - len(s)) for s in sequences])

    def build(batch: list[dict]) -> dict:
        input_ids = pad([b["input_ids"] for b in batch], pad_id)
        return {
            "input_ids": input_ids,
            "attention_mask": (input_ids != pad_id).long(),
            "labels": pad([b["labels"] for b in batch], -100),
        }

    return build


def translation_loss(model, batch: dict, label_smoothing: float, chunk: int = LOSS_CHUNK) -> torch.Tensor:
    """Mean label-smoothed cross-entropy over the target tokens, in bounded memory.

    NLLB has about 256,000 output tokens, so the logits of a whole padded batch need
    several gigabytes. Only real target tokens are projected, a chunk at a time.
    """
    labels = batch["labels"]
    decoder_input_ids = shift_tokens_right(labels, model.config.pad_token_id, model.config.decoder_start_token_id)
    hidden = model.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
        decoder_input_ids=decoder_input_ids, use_cache=False,
    ).last_hidden_state
    keep = labels != -100
    states, targets = hidden[keep], labels[keep]

    def chunk_loss(part: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.cross_entropy(
            model.lm_head(part).float(), wanted, label_smoothing=label_smoothing, reduction="sum"
        )

    total = sum(
        checkpoint(chunk_loss, states[start : start + chunk], targets[start : start + chunk], use_reentrant=False)
        for start in range(0, len(targets), chunk)
    )
    return total / len(targets)


@torch.inference_mode()
def dev_chrf(model, tokenizer, rows: list[dict], max_length: int) -> dict[str, float]:
    """chrF++ per direction on dev, decoded like the test runs (beam 4)."""
    model.eval()
    scores = {}
    num_beams = load_config("translate")["num_beams"]
    for direction, (source, target) in DIRECTION_LANGUAGES.items():
        tokenizer.src_lang = source
        hypotheses: list[str] = []
        for start in range(0, len(rows), 8):
            batch = tokenizer(
                [r[source] for r in rows[start : start + 8]], return_tensors="pt",
                padding=True, truncation=True, max_length=max_length,
            ).to(model.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model.generate(
                    **batch, forced_bos_token_id=tokenizer.convert_tokens_to_ids(target),
                    num_beams=num_beams, max_new_tokens=max_length * 2, max_length=None,
                )
            hypotheses.extend(tokenizer.batch_decode(output, skip_special_tokens=True))
        scores[direction] = round(
            CHRF(word_order=2).corpus_score(
                [normalize_for_scoring(h, target) for h in hypotheses],
                [[normalize_for_scoring(r[target], target) for r in rows]],
            ).score,
            2,
        )
    return scores


def train() -> None:
    config = load_config("lora")
    spec = load_config("models")["translation"]
    transformers.set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(spec["name"], revision=spec["revision"])
    base = AutoModelForSeq2SeqLM.from_pretrained(spec["name"], revision=spec["revision"])
    model = get_peft_model(
        base,
        LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM, r=config["rank"], lora_alpha=config["alpha"],
            lora_dropout=config["dropout"], target_modules=config["target_modules"],
        ),
    ).to("cuda")
    trainable, total = model.get_nb_trainable_parameters()

    train_rows = list(read_jsonl(SPLITS / "train.jsonl.gz"))
    dev_rows = random.Random(config["seed"]).sample(
        list(read_jsonl(SPLITS / "dev.jsonl.gz")), config["dev_selection_pairs"]
    )
    examples = encode_pairs(tokenizer, train_rows, config["max_length"])
    loader = DataLoader(
        examples, batch_size=config["batch_size"], shuffle=True,
        collate_fn=collate(tokenizer.pad_token_id),
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["learning_rate"], weight_decay=config["weight_decay"],
    )
    updates = math.ceil(len(loader) / config["accumulation_steps"]) * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(updates * config["warmup_ratio"]), updates)

    log: dict = {
        "base_model": spec, "config": config, "train_pairs": len(train_rows),
        "trainable_parameters": trainable, "total_parameters": total,
        "hardware": torch.cuda.get_device_name(0),
        "dev_chrf_before_training": dev_chrf(model, tokenizer, dev_rows, config["max_length"]),
        "epochs": [],
    }
    best = -1.0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        started, losses = time.time(), []
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                # get_base_model() is the translation model with the LoRA layers inside.
                loss = translation_loss(model.get_base_model(), batch, config["label_smoothing"])
            (loss / config["accumulation_steps"]).backward()
            losses.append(loss.item())
            if step % config["accumulation_steps"] == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if step % 250 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} loss {sum(losses[-250:]) / 250:.3f}", flush=True)
        torch.cuda.empty_cache()  # give the training buffers back before decoding
        chrf = dev_chrf(model, tokenizer, dev_rows, config["max_length"])
        mean = sum(chrf.values()) / len(chrf)
        log["epochs"].append(
            {"epoch": epoch, "train_loss": round(sum(losses) / len(losses), 4), "dev_chrf++": chrf,
             "minutes": round((time.time() - started) / 60, 1)}
        )
        print(log["epochs"][-1], flush=True)
        if mean > best:
            best = mean
            model.save_pretrained(OUTPUT)
            # Replace the empty template that peft writes.
            (OUTPUT / "README.md").write_text(MODEL_CARD, encoding="utf-8", newline="\n")
            log["best_epoch"] = epoch
        write_json(OUTPUT / "training_log.json", log)


if __name__ == "__main__":
    train()
