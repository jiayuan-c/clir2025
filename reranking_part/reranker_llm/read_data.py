#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Download MLQA locally (NO proxy).
We ONLY download monolingual configs mlqa.{lang}.{lang} to get:
- example["id"]  (this must match your TREC qid)
- example["question"] text for that language

Saved structure:
reranker llm/mlqa/mlqa.{lang}.{lang}/{split}
"""

from pathlib import Path
from datasets import load_dataset

# 保存到 reranker llm/mlqa/ 下面（跟你截图一致）
OUT = Path(__file__).resolve().parent / "mlqa"
OUT.mkdir(parents=True, exist_ok=True)


QUERY_LANGS_NEEDED = ["en", "hi", "vi", "zh", "de", "es"]
SPLITS = ["validation"]  # 你文件名是 dev，一般对应 MLQA validation。需要 test 再加上。

def main():
    for lang in QUERY_LANGS_NEEDED:
        cfg = f"mlqa.{lang}.{lang}"
        for split in SPLITS:
            print(f"\n⬇️ Downloading {cfg} / {split}")
            ds = load_dataset(
                "facebook/mlqa",
                cfg,
                split=split,
                trust_remote_code=True
            )
            out_dir = OUT / cfg / split
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            ds.save_to_disk(out_dir)
            print(f"✅ Saved to {out_dir} | {len(ds)} samples")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Data loader for your CLIR reranking setup.

INPUTS (your current folder structure):
- TREC_DIR/*.trec
  format: qid Q0 doc_id rank score run
- M3_DOC_DIR/*.docs.jsonl
  format: {"doc_id": "...", "text": "..."} one per line
- mlqa/mlqa.{lang}.{lang}/validation  (downloaded via download_mlqa_local.py)
  used ONLY to map qid -> question text by example["id"]

OUTPUT:
- RERANK_INPUT_DIR/*.jsonl
  each line:
  {
    "qid": "...",
    "query_lang": "...",
    "doc_lang": "...",
    "question": "...",
    "candidates": [
      {"doc_id": "...", "text": "...", "rank": 1, "score": 0.12},
      ...
    ]
  }

IMPORTANT:
- We DO NOT generate qid by hashing.
- We use MLQA example["id"] as qid to match your TREC.
- We DO NOT rebuild corpus from MLQA. We read doc text from your M3_DOC_DIR jsonl.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

# -------------------------
# Paths (relative to this file)
# -------------------------
BASE = Path(__file__).resolve().parent
TREC_DIR = BASE / "TREC_DIR"
M3_DOC_DIR = BASE / "M3_DOC_DIR"
MLQA_DIR = BASE / "mlqa"
OUT_DIR = BASE / "RERANK_INPUT_DIR"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLIT = "dev"          # your trec filenames start with dev-
MLQA_SPLIT = "validation"

# -------------------------
# Your exact language pairs from filenames
# -------------------------
LANG_PAIRS = [
    ("en", "en"),
    ("en", "hi"),
    ("en", "vi"),
    ("en", "zh"),
    ("zh", "de"),
    ("zh", "en"),
    ("zh", "es"),
    ("zh", "zh"),
]
# meaning: (context_lang, question_lang)

# -------------------------
# Utils
# -------------------------
def trec_path(context_lang: str, question_lang: str) -> Path:
    return TREC_DIR / f"{SPLIT}-context-{context_lang}-question-{question_lang}.trec"

def docs_path(context_lang: str, question_lang: str) -> Path:
    return M3_DOC_DIR / f"{SPLIT}-context-{context_lang}-question-{question_lang}.docs.jsonl"

def load_questions_by_id(question_lang: str) -> Dict[str, str]:
    """
    Load monolingual MLQA for that language and build:
    qid(example["id"]) -> question text
    """
    ds_dir = MLQA_DIR / f"mlqa.{question_lang}.{question_lang}" / MLQA_SPLIT
    if not ds_dir.exists():
        raise FileNotFoundError(
            f"MLQA local dataset not found: {ds_dir}\n"
            f"Run: python download_mlqa_local.py"
        )

    # local load_from_disk (no HF request)
    from datasets import load_from_disk
    ds = load_from_disk(str(ds_dir))

    qmap = {}
    for ex in ds:
        # MLQA has stable id field
        qid = ex.get("id")
        qtext = ex.get("question")
        if qid and qtext:
            qmap[qid] = qtext
    return qmap

def load_doc_text_map(doc_jsonl: Path) -> Dict[str, str]:
    """
    doc_id -> text from your M3_DOC_DIR jsonl
    """
    if not doc_jsonl.exists():
        raise FileNotFoundError(f"Docs jsonl not found: {doc_jsonl}")

    mp = {}
    with doc_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            doc_id = obj.get("doc_id")
            text = obj.get("text")
            if doc_id is not None and text is not None:
                mp[doc_id] = text
    return mp

def load_trec_grouped(trec_file: Path, top_k: int = 20) -> Dict[str, List[dict]]:
    """
    qid -> list of candidates
    """
    if not trec_file.exists():
        raise FileNotFoundError(f"TREC file not found: {trec_file}")

    grouped: Dict[str, List[dict]] = {}
    with trec_file.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            qid = parts[0]
            doc_id = parts[2]
            rank = int(parts[3])
            score = float(parts[4])

            grouped.setdefault(qid, []).append({
                "doc_id": doc_id,
                "rank": rank,
                "score": score
            })

    # sort & cut top_k
    for qid in list(grouped.keys()):
        grouped[qid].sort(key=lambda x: x["rank"])
        grouped[qid] = grouped[qid][:top_k]
    return grouped

def infer_doc_lang_from_docid(doc_id: str) -> str:
    """
    Your doc_id format: doc-X-Y (Y is language index)
    0=ar,1=de,2=en,3=es,4=hi,5=vi,6=zh
    """
    try:
        y = int(doc_id.split("-")[-1])
    except Exception:
        return "unknown"
    return {0:"ar",1:"de",2:"en",3:"es",4:"hi",5:"vi",6:"zh"}.get(y, "unknown")

def build_rerank_jsonl(context_lang: str, question_lang: str, top_k: int = 20) -> Path:
    tpath = trec_path(context_lang, question_lang)
    dpath = docs_path(context_lang, question_lang)

    print(f"\n=== Building pair: context={context_lang}, question={question_lang} ===")
    print(f"TREC: {tpath.name}")
    print(f"DOCS: {dpath.name}")

    qmap = load_questions_by_id(question_lang)
    docmap = load_doc_text_map(dpath)
    trec = load_trec_grouped(tpath, top_k=top_k)

    out_file = OUT_DIR / f"{SPLIT}-context-{context_lang}-question-{question_lang}.rerank_input.jsonl"

    matched_q = 0
    missing_q = 0
    missing_doc = 0
    written = 0

    with out_file.open("w", encoding="utf-8") as w:
        for qid, cands in trec.items():
            qtext = qmap.get(qid)
            if qtext is None:
                missing_q += 1
                continue

            matched_q += 1
            out_cands = []
            for c in cands:
                text = docmap.get(c["doc_id"])
                if text is None:
                    missing_doc += 1
                    continue
                out_cands.append({
                    "doc_id": c["doc_id"],
                    "doc_lang": infer_doc_lang_from_docid(c["doc_id"]),
                    "text": text,
                    "rank": c["rank"],
                    "score": c["score"],
                })

            if not out_cands:
                continue

            row = {
                "qid": qid,
                "query_lang": question_lang,
                "context_lang": context_lang,
                "question": qtext,
                "candidates": out_cands
            }
            w.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

    print(f"qid matched (has question text): {matched_q}")
    print(f"qid missing in MLQA map: {missing_q}")
    print(f"doc missing in docs.jsonl: {missing_doc}")
    print(f"written queries: {written}")
    print(f" Output: {out_file}")
    return out_file

def main():
    for context_lang, question_lang in LANG_PAIRS:
        build_rerank_jsonl(context_lang, question_lang, top_k=20)

if __name__ == "__main__":
    main()
