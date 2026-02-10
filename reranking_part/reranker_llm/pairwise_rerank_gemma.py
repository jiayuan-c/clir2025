#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pairwise Reranking for MLQA (Gemma-7B-IT) from prebuilt rerank_input.jsonl

Input:
- RERANK_INPUT_DIR/*.rerank_input.jsonl
  each line:
  {
    "qid": "...",
    "query_lang": "...",
    "context_lang": "...",
    "question": "...",
    "candidates": [
      {"doc_id": "...", "doc_lang": "...", "text": "...", "rank": 1, "score": 0.12},
      ...
    ]
  }

Output:
- OUT_DIR/*.gemma7b.pairwise.trec
  each line:
  qid Q0 doc_id rank score gemma7b_pairwise
"""


import json
from pathlib import Path
from tqdm import tqdm


# transformers hack: Gemma → LLaMA
# llmrankers expects llama-like model_type

from transformers import AutoConfig

_orig_from_pretrained = AutoConfig.from_pretrained

def hacked_from_pretrained(*args, **kwargs):
    out = _orig_from_pretrained(*args, **kwargs)

    # common case: config object
    if hasattr(out, "model_type") and out.model_type == "gemma":
        print(" HACK: treating gemma as llama for llmrankers")
        out.model_type = "llama"
        return out

    # edge: some loaders return tuple
    if isinstance(out, tuple):
        cfg, extra = out
        if hasattr(cfg, "model_type") and cfg.model_type == "gemma":
            print(" HACK: treating gemma as llama for llmrankers")
            cfg.model_type = "llama"
        return cfg, extra

    return out

AutoConfig.from_pretrained = hacked_from_pretrained


# HF / LLMRankers

from transformers import AutoTokenizer
from llmrankers.pairwise import PairwiseLlmRanker
from llmrankers.rankers import SearchResult

import llmrankers.pairwise as pw
pw.T5Tokenizer = AutoTokenizer  # tokenizer patch


# Path config (EDIT HERE ONLY)

BASE = Path(__file__).resolve().parent


RERANK_INPUT_DIR = BASE / "RERANK_INPUT_DIR"

）
OUT_DIR = BASE / "m3-test-pairwise-gemma"


MODEL_PATH = BASE / "models" / "gemma-7b-it"

OUT_DIR.mkdir(parents=True, exist_ok=True)


# Hyperparams

DEVICE = "cuda"
TOP_K = 20
PAIRWISE_K = 10
QUERY_LEN = 128
PASSAGE_LEN = 256


# Helpers

def parse_langs(fname: str):
    """
    dev-context-en-question-zh.rerank_input.jsonl
    -> (context_lang, question_lang)
    """
    m = re.match(r"dev-context-(\w+)-question-(\w+)\.rerank_input\.jsonl$", fname)
    if not m:
        raise ValueError(f"Bad filename: {fname}")
    return m.group(1), m.group(2)

def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


# Verbose monkey patch


def patch_pairwise_verbose(ranker: PairwiseLlmRanker):
    original_compare = ranker.compare

    def verbose_compare(query, passages):
        result, meta = original_compare(query, passages)

        print("\n" + "=" * 70)
        print("[QUERY]")
        print(query)

        print("\n[DOC A]")
        print(passages[0])

        print("\n[DOC B]")
        print(passages[1])

        print("\n[MODEL OUTPUT]")
        print(meta)

        print("\n[DECISION]")
        print("Winner:", "A" if result == 0 else "B")
        print("=" * 70)

        return result, meta

    ranker.compare = verbose_compare



def main():
    print("\n Pairwise reranking start (Gemma-7B-IT) [from RERANK_INPUT_DIR]")

    # build ranker (unchanged)
    ranker = PairwiseLlmRanker(
        model_name_or_path=str(MODEL_PATH),
        tokenizer_name_or_path=str(MODEL_PATH),
        device=DEVICE,
        method="bubblesort",
        k=PAIRWISE_K,
        batch_size=2,
    )
    ranker.tokenizer.pad_token = ranker.tokenizer.eos_token


    patch_pairwise_verbose(ranker)

    if not RERANK_INPUT_DIR.exists():
        raise FileNotFoundError(f"RERANK_INPUT_DIR not found: {RERANK_INPUT_DIR}")

    for in_file in sorted(RERANK_INPUT_DIR.glob("*.rerank_input.jsonl")):
        print(f"\nProcessing {in_file.name}")
        ctx_lang, q_lang = parse_langs(in_file.name)

        out_path = OUT_DIR / in_file.name.replace(
            ".rerank_input.jsonl", ".gemma7b.pairwise.trec"
        )

        written_lines = 0

        with out_path.open("w", encoding="utf-8") as fout:
            for row in tqdm(iter_jsonl(in_file), desc="Reranking"):
                qid = row.get("qid")
                question = row.get("question")
                candidates = row.get("candidates", [])

                if not qid or not question or not candidates:
                    continue

                # query (unchanged: truncate)
                query = ranker.truncate(question, QUERY_LEN)

                # ensure same behavior as original pipeline:
                # sort by rank then keep TOP_K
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

                # rerank (unchanged)
                reranked = ranker.rerank(query, ranking)

                # write TREC (unchanged)
                for rank, d in enumerate(reranked, 1):
                    fout.write(
                        f"{qid}\tQ0\t{d.docid}\t{rank}\t{d.score}\tgemma7b_pairwise\n"
                    )
                    written_lines += 1

        print(f" Written {out_path} | lines={written_lines} | ctx={ctx_lang} q={q_lang}")

    print("\ All done successfully!")


if __name__ == "__main__":
    main()
