---
base_model: facebook/nllb-200-distilled-600M
library_name: peft
license: cc-by-nc-4.0
---

# LoRA adapter for Dari-Pashto translation

Adapter on the frozen `facebook/nllb-200-distilled-600M`, trained in both directions
on the cleaned pairs in `data/splits/train.jsonl.gz` with `python -m src.train_lora`.
Settings and dev scores per epoch are in `training_log.json`; the saved weights are
those of the best epoch on dev. Non-commercial use, like the base model.
