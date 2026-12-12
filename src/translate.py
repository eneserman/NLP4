"""Translate a frozen evaluation set with the direct or the pivot route.

Usage: python -m src.translate --direction prs-pbt --route direct [--dataset flores]
Both routes use the same checkpoint and decoding settings; the pivot route calls
the model twice and keeps the English intermediate string.
"""

from __future__ import annotations

import argparse
import platform
import subprocess
from datetime import datetime, timezone

import torch
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.common import ENGLISH, ROOT, RUNS, load_config, sha256_file, write_json, write_jsonl
from src.runs import DIRECTION_LANGUAGES, Run
from src.testset import load_items
from src.textnorm import normalize


class Translator:
    def __init__(self, adapter: str | None = None) -> None:
        self.config = load_config("translate")
        self.spec = load_config("models")["translation"]
        transformers.set_seed(self.config["seed"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = getattr(torch, self.config["dtype"]) if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec["name"], revision=self.spec["revision"])
        model = AutoModelForSeq2SeqLM.from_pretrained(
            self.spec["name"], revision=self.spec["revision"], torch_dtype=dtype
        )
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        self.model = model.to(self.device).eval()

    def language_token(self, language: str) -> int:
        token_id = self.tokenizer.convert_tokens_to_ids(language)
        if token_id == self.tokenizer.unk_token_id:
            raise ValueError(f"{language} is not a language token of {self.spec['name']}")
        return token_id

    @torch.inference_mode()
    def translate(self, texts: list[str], source: str, target: str) -> list[str]:
        self.language_token(source)
        self.tokenizer.src_lang = source
        # Batch similar lengths together to limit padding, then restore the input order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        outputs: list[str] = [""] * len(texts)
        size = self.config["batch_size"]
        for start in range(0, len(order), size):
            indices = order[start : start + size]
            batch = self.tokenizer(
                [texts[i] for i in indices],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config["max_input_tokens"],
            ).to(self.device)
            generated = self.model.generate(
                **batch,
                forced_bos_token_id=self.language_token(target),
                num_beams=self.config["num_beams"],
                max_new_tokens=self.config["max_new_tokens"],
                max_length=None,
                do_sample=False,
            )
            for i, text in zip(indices, self.tokenizer.batch_decode(generated, skip_special_tokens=True)):
                outputs[i] = text.strip()
            if (start // size) % 50 == 0:
                print(f"{source}->{target}: {start + len(indices)}/{len(texts)}", flush=True)
        return outputs


def git_commit() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip()


def run_translation(translator: Translator, run: Run, adapter: str | None = None) -> None:
    items = load_items(run.dataset)
    source, target = DIRECTION_LANGUAGES[run.direction]
    sources = [normalize(item[source], source) for item in items]
    started = datetime.now(timezone.utc)
    if run.route == "pivot":
        english = translator.translate(sources, source, ENGLISH)
        hypotheses = translator.translate(english, ENGLISH, target)
    else:
        english = [None] * len(sources)
        hypotheses = translator.translate(sources, source, target)

    directory = RUNS / run.run_id
    rows = [
        {"id": item["id"], "source": s, **({"english": e} if e is not None else {}), "hypothesis": h}
        for item, s, e, h in zip(items, sources, english, hypotheses)
    ]
    write_jsonl(directory / "outputs.jsonl", rows)
    write_json(
        directory / "run_record.json",
        {
            "run_id": run.run_id,
            "direction": f"{source} -> {target}",
            "route": run.route,
            "calls": [f"{source}->{ENGLISH}", f"{ENGLISH}->{target}"] if run.route == "pivot" else [f"{source}->{target}"],
            "checkpoint": translator.spec["name"],
            "checkpoint_revision": translator.spec["revision"],
            "adapter": adapter,
            "decoding": translator.config,
            "date_utc": started.isoformat(timespec="seconds"),
            "duration_seconds": round((datetime.now(timezone.utc) - started).total_seconds()),
            "hardware": torch.cuda.get_device_name(0) if translator.device == "cuda" else platform.processor(),
            "libraries": {"torch": torch.__version__, "transformers": transformers.__version__},
            "git_commit": git_commit(),
            "dataset": run.dataset,
            "items": len(items),
            "test_set_sha256": sha256_file(ROOT / "data" / "splits" / "test.jsonl") if run.dataset == "tico19" else None,
            "output_file": f"runs/{run.run_id}/outputs.jsonl",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=sorted(DIRECTION_LANGUAGES), required=True)
    parser.add_argument("--route", choices=("direct", "pivot", "lora"), required=True)
    parser.add_argument("--dataset", choices=("tico19", "flores"), default="tico19")
    parser.add_argument("--adapter", help="LoRA adapter directory (required for --route lora)")
    arguments = parser.parse_args()
    if (arguments.route == "lora") != bool(arguments.adapter):
        parser.error("--adapter and --route lora go together")
    run = Run(arguments.direction, arguments.route, arguments.dataset)
    run_translation(Translator(arguments.adapter), run, arguments.adapter)


if __name__ == "__main__":
    main()
