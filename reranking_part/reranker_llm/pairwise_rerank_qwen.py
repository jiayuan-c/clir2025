#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pairwise Reranking for MLQA (Qwen2.5-7B-Instruct) from prebuilt rerank_input.jsonl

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
- OUT_DIR/*.qwen25.pairwise.trec
  each line:
  qid Q0 doc_id rank score qwen25_pairwise
"""


import re
import json
from pathlib import Path
from tqdm import tqdm


# HF / LLMRankers

from transformers import AutoTokenizer
from llmrankers.pairwise import PairwiseLlmRanker
from llmrankers.rankers import SearchResult


import llmrankers.pairwise as pw
pw.T5Tokenizer = AutoTokenizer


BASE = Path(__file__).resolve().parent

RERANK_INPUT_DIR = BASE / "RERANK_INPUT_DIR"
OUT_DIR = BASE / "m3-test-pairwise-qwen"
MODEL_PATH = BASE / "models" / "Qwen2.5-7B-Instruct"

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

def iter_rerank_inputs(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


# Verbose monkey-patch

def patch_pairwise_verbose(ranker: PairwiseLlmRanker):
    original_compare = ranker.compare

    def verbose_compare(query, passages):
        result, meta = original_compare(query, passages)

        print("\n" + "=" * 80)
        print("[QUERY]")
        print(query)

        print("\n[DOC A]")
        print(passages[0])

        print("\n[DOC B]")
        print(passages[1])

        print("\n[MODEL OUTPUT]")
        if isinstance(meta, str):
            print(meta)
        elif isinstance(meta, dict):
            print(meta.get("raw_output", meta))
        else:
            print(meta)

        print("\n[DECISION]")
        print("Winner:", "A" if result == 0 else "B")
        print("=" * 80)

        return result, meta

    ranker.compare = verbose_compare


def main():
    print("\n Pairwise reranking start (Qwen2.5-7B) [from RERANK_INPUT_DIR]")


    if not RERANK_INPUT_DIR.exists():
        raise FileNotFoundError(f"RERANK_INPUT_DIR not found: {RERANK_INPUT_DIR}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"MODEL_PATH not found: {MODEL_PATH}\n"
            f"Please download model weights locally and place them under: {MODEL_PATH}"
        )

    ranker = PairwiseLlmRanker(
        model_name_or_path=str(MODEL_PATH),
        tokenizer_name_or_path=str(MODEL_PATH),
        device=DEVICE,
        method="bubblesort",
        k=PAIRWISE_K,
        batch_size=2,
    )

    # Qwen must set a pad_token
    ranker.tokenizer.pad_token = ranker.tokenizer.eos_token

    patch_pairwise_verbose(ranker)

    for in_file in sorted(RERANK_INPUT_DIR.glob("*.rerank_input.jsonl")):
        print(f"\n Processing {in_file.name}")
        ctx_lang, q_lang = parse_langs_from_rerank_input(in_file.name)

        out_path = OUT_DIR / in_file.name.replace(
            ".rerank_input.jsonl", ".qwen25.pairwise.trec"
        )

        written_lines = 0

        with out_path.open("w", encoding="utf-8") as fout:
            for row in tqdm(iter_rerank_inputs(in_file), desc="Reranking"):
                qid = row.get("qid")
                question = row.get("question")
                candidates = row.get("candidates", [])

                if not qid or not question or not candidates:
                    continue

                query = ranker.truncate(question, QUERY_LEN)

                # keep candidate selection stable: sort by rank then take TOP_K
                candidates = sorted(candidates, key=lambda x: x.get("rank", 10**9))[:TOP_K]

                ranking = []
                for c in candidates:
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
                        f"{qid}\tQ0\t{d.docid}\t{rank}\t{d.score}\tqwen25_pairwise\n"
                    )
                    written_lines += 1

        print(f" Written {out_path} | lines={written_lines} | ctx={ctx_lang} q={q_lang}")

    print("\n All done successfully!")

# ============================================================
if __name__ == "__main__":
    main()

