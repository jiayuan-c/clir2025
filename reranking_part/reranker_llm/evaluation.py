#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Evaluation Module for Cross-lingual Reranking (MLQA / M3)

Metrics:
- Recall@k
- MRR
- nDCG@k

Input:
- qrels: TREC format
- run files: TREC format (reranking output)

Output:
- pandas DataFrame
"""

import re
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from collections import defaultdict
from pathlib import Path
from scipy import stats

# QRELS & RUN LOADING


def load_qrels(qrels_path: str) -> Dict[str, Dict[str, int]]:
    """
    Load qrels file in TREC format
    Format: qid 0 docid relevance
    """
    qrels = defaultdict(dict)

    with open(qrels_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            qid, _, docid, rel = parts[:4]
            qrels[qid][docid] = int(rel)

    return dict(qrels)


def load_run(run_path: str) -> Dict[str, List[Tuple[str, float]]]:
    """
    Load run file in TREC format
    Format: qid Q0 docid rank score tag
    """
    run = defaultdict(list)

    with open(run_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            qid, _, docid, rank, score, _ = parts
            run[qid].append((docid, float(score), int(rank)))

    # sort by rank
    for qid in run:
        run[qid].sort(key=lambda x: x[2])
        run[qid] = [(docid, score) for docid, score, _ in run[qid]]

    return dict(run)


# METRICS

def recall_at_k(qrels, run, k=20):
    scores = {}
    for qid, docs in run.items():
        if qid not in qrels:
            continue

        relevant = {d for d, r in qrels[qid].items() if r > 0}
        if not relevant:
            continue

        retrieved = {d for d, _ in docs[:k]}
        scores[qid] = len(relevant & retrieved) / len(relevant)

    return scores


def mrr(qrels, run):
    scores = {}
    for qid, docs in run.items():
        if qid not in qrels:
            continue

        relevant = {d for d, r in qrels[qid].items() if r > 0}
        if not relevant:
            continue

        rr = 0.0
        for rank, (docid, _) in enumerate(docs, 1):
            if docid in relevant:
                rr = 1.0 / rank
                break

        scores[qid] = rr

    return scores


def dcg_at_k(rels, k):
    rels = np.array(rels[:k])
    if len(rels) == 0:
        return 0.0
    return np.sum(rels / np.log2(np.arange(len(rels)) + 2))


def ndcg_at_k(qrels, run, k=10):
    scores = {}

    for qid, docs in run.items():
        if qid not in qrels:
            continue

        rels = [qrels[qid].get(docid, 0) for docid, _ in docs[:k]]
        dcg = dcg_at_k(rels, k)

        ideal = sorted(qrels[qid].values(), reverse=True)
        idcg = dcg_at_k(ideal, k)

        scores[qid] = dcg / idcg if idcg > 0 else 0.0

    return scores


def calculate_all_metrics(qrels, run, k_recall=20, k_ndcg=10):
    recall_scores = recall_at_k(qrels, run, k_recall)
    mrr_scores = mrr(qrels, run)
    ndcg_scores = ndcg_at_k(qrels, run, k_ndcg)

    return {
        f"Recall@{k_recall}": np.mean(list(recall_scores.values())),
        "MRR": np.mean(list(mrr_scores.values())),
        f"nDCG@{k_ndcg}": np.mean(list(ndcg_scores.values())),
        "num_queries": len(recall_scores),
    }


# EVALUATOR

class Evaluator:
    def __init__(self, qrels=None):
        self.qrels = qrels or {}

    def load_qrels(self, path):
        self.qrels = load_qrels(path)

    def evaluate_run_file(self, run_path, k_recall=20, k_ndcg=10):
        run = load_run(run_path)
        return calculate_all_metrics(self.qrels, run, k_recall, k_ndcg)


# BATCH EVALUATION → TABLE

def evaluate_runs_to_table(qrels_path, run_dir, k_recall=20, k_ndcg=10):
    evaluator = Evaluator()
    evaluator.load_qrels(qrels_path)

    rows = []
    run_dir = Path(run_dir)

    for run_file in sorted(run_dir.glob("*.trec")):
        m = re.match(r"dev-context-(\w+)-question-(\w+)\.", run_file.name)
        if not m:
            continue

        ctx_lang, q_lang = m.group(1), m.group(2)
        metrics = evaluator.evaluate_run_file(run_file, k_recall, k_ndcg)

        rows.append({
            "context_lang": ctx_lang,
            "question_lang": q_lang,
            f"nDCG@{k_ndcg}": metrics[f"nDCG@{k_ndcg}"],
            "MRR": metrics["MRR"],
            f"Recall@{k_recall}": metrics[f"Recall@{k_recall}"],
            "num_queries": metrics["num_queries"]
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(["context_lang", "question_lang"]).reset_index(drop=True)
    return df


if __name__ == "__main__":

    QRELS_PATH = "../data/qrels/mlqa.qrels.trec"
    RUN_DIR = "../data/m3-test-pairwise-llama"

    df = evaluate_runs_to_table(
        qrels_path=QRELS_PATH,
        run_dir=RUN_DIR,
        k_recall=20,
        k_ndcg=10
    )

    print(df)
    df.to_csv("reranking_results_llama.csv", index=False)
