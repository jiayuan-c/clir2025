'''
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Download MLQA dataset locally (correct config names)
"""

import os
from datasets import load_dataset

# HuggingFace cache

HF_CACHE = "../data/mlqa"
os.environ["HF_HOME"] = HF_CACHE
os.environ["HF_DATASETS_CACHE"] = HF_CACHE

LANGS = ["ar", "de", "en", "es", "hi", "vi", "zh"]
SPLITS = ["validation", "test"]

def main():
    for lang in LANGS:
        config = f"mlqa.{lang}.{lang}"
        for split in SPLITS:
            print(f"\n Downloading {config} / {split}")

            ds = load_dataset(
                "facebook/mlqa",
                config,
                split=split,
                trust_remote_code=True,
            )

            print(f" Done: {config} / {split} | {len(ds)} samples")

if __name__ == "__main__":
    main()
'''
from datasets import load_dataset
from pathlib import Path

OUT = Path("mlqa")
OUT.mkdir(exist_ok=True)


configs = [
    "mlqa.en.en",
    "mlqa.hi.en",
    "mlqa.vi.en",
    "mlqa.zh.en",
    "mlqa.de.zh",
    "mlqa.en.zh",
    "mlqa.es.zh",
    "mlqa.zh.zh",
]

for cfg in configs:
    print(f"\n⬇ Downloading {cfg}")

    ds = load_dataset(
        "facebook/mlqa",
        cfg,
        trust_remote_code=True
    )

    out_dir = OUT / cfg
    ds.save_to_disk(out_dir)

    print(f" Saved to {out_dir}")
