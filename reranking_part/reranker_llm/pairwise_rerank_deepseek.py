#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pairwise Reranking for MLQA (DeepSeek-7B) from prebuilt rerank_input.jsonl

Input:
- RERANK_INPUT_DIR/*.rerank_input.jsonl
  each line:
  {
    "qid": "...",
    "question": "...",
    "candidates": [
      {"doc_id": "...", "text": "...", "rank": 1, "score": 0.12, ...},
      ...
    ]
  }

Output:
- OUT_DIR/*.deepseek7b.pairwise.trec
"""

import os
import re
import json
from pathlib import Path
from tqdm import tqdm

from transformers import AutoTokenizer
from llmrankers.pairwise import PairwiseLlmRanker
from llmrankers.rankers import SearchResult

import llmrankers.pairwise as pw
pw.T5Tokenizer = AutoTokenizer  # patch tokenizer bug

# -----------------------
# Paths (repo-relative)
# -----------------------
BASE = Path(__file__).resolve().parent

RERANK_INPUT_DIR = BASE / "RERANK_INPUT_DIR"
OUT_DIR = BASE / "m3-test-pairwise-deepseek"
MODEL_PATH = BASE / "models" / "deepseek-llm-7b-chat"

OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda"
TOP_K = 20
PAIRWISE_K = 10
QUERY_LEN = 128
PASSAGE_LEN = 256

def parse_langs_from_rerank_input(fname: str):
    # dev-context-en-question-zh.rerank_input.jsonl
    m = re.match(r"dev-context-(\w+)-question-(\w+)\.rerank_input\.jsonl$", fname)
    if not m:
        raise ValueError(f"Bad filename: {fname}")
    return m.group(1), m.group(2)

def iter_rerank_rows(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

def main():
    print("\n Pairwise reranking start (DeepSeek-7B) [from RERANK_INPUT_DIR]")

    if not RERANK_INPUT_DIR.exists():
        raise FileNotFoundError(f"RERANK_INPUT_DIR not found: {RERANK_INPUT_DIR}")
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(f"MODEL_PATH not found: {MODEL_PATH}")

    ranker = PairwiseLlmRanker(
        model_name_or_path=str(MODEL_PATH),
        tokenizer_name_or_path=str(MODEL_PATH),
        device=DEVICE,
        method="bubblesort",
        k=PAIRWISE_K,
        batch_size=2,
    )
    # DeepSeek uses LLaMA-style tokenizer
    ranker.tokenizer.pad_token = ranker.tokenizer.eos_token

    for in_file in sorted(RERANK_INPUT_DIR.glob("*.rerank_input.jsonl")):
        print(f"\n Processing {in_file.name}")
        ctx_lang, q_lang = parse_langs_from_rerank_input(in_file.name)

        out_path = OUT_DIR / in_file.name.replace(
            ".rerank_input.jsonl", ".deepseek7b.pairwise.trec"
        )

        written_lines = 0

        with out_path.open("w", encoding="utf-8") as fout:
            for row in tqdm(iter_rerank_rows(in_file), desc="Reranking"):
                qid = row.get("qid")
                question = row.get("question")
                candidates = row.get("candidates", [])

                if not qid or not question or not candidates:
                    continue

                query = ranker.truncate(question, QUERY_LEN)

                # Keep same behavior: use top-K candidates as provided
                ranking = []
                for c in candidates[:TOP_K]:
                    doc_id = c.get("doc_id")
                    text = c.get("text")
                    score = c.get("score", 0.0)

                    if not doc_id or not text:
                        continue

                    ranking.append(
                        SearchResult(
                            docid=doc_id,
                            score=float(score),
                            text=ranker.truncate(text, PASSAGE_LEN)
                        )
                    )

                if not ranking:
                    continue

                reranked = ranker.rerank(query, ranking)

                for rank, d in enumerate(reranked, 1):
                    fout.write(
                        f"{qid}\tQ0\t{d.docid}\t{rank}\t{d.score}\tdeepseek_pairwise\n"
                    )
                    written_lines += 1

        print(f" Written {out_path} | lines={written_lines} | ctx={ctx_lang} q={q_lang}")

    print("\n All done successfully!")

if __name__ == "__main__":
    main()
