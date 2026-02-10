# group5 
# Evaluating Cross-lingual Information Retrieval Performance of English-based and Chinese-based LLMs

This repository contains the datasets, code, and evaluation scripts to reproduce the results of our experiment.

## Structure

`retrieval_part/`: First-stage dense retrieval and evaluation

`reranking_part/`: Second-stage llm reranking and evaluation

## Datasets
We used MLQA's dev set for our experiment, covering six languages (e.g. EN, DE, ES, ZH, HI, VI). You can directly download the json flies from `data/dev/` or download the whole dataset from https://github.com/facebookresearch/MLQA.

## Running Experiments
### 1. First-stage retrieval
The MLQA doesn't provide a qrel file, so use the `qrels_building.py` to get qrel file from every json file from the dataset.

The main retrieval experiment was run on Google colab with an NVIDIA T4 GPU using `dense_retrieval_all.ipynb`. After running this you will get all the run trec files of each bi-encoder model (e.g. e5, m3, mgte). Each run file contains top 20 retrieved document for each query of a language pair, the format is like `qid Q0 docid score tag`.

Then use `retrieval_evaluation.ipynb` to evaluate the performance of three bi-encoders, metrics used are MRR, Recall@20 and nDCG@10. The results are stored in directory `retrieval_eval/` in `.csv` file.

### 2. Second-stage reranking
This repository contains scripts for preparing reranking inputs and producing second-stage reranking runs for MLQA-based CLIR experiments.


## Data Sources
We need three inputs:

1) MLQA 
Used only to map `qid -> question text` via `example["id"]` and `example["question"]`.

2) First-stage retrieval runs (TREC format) 
Files under `TREC_DIR/`, each line:
- `qid`: query id (matches MLQA `example["id"]`)
- `doc_id`: document id from first-stage retriever
- `rank`: rank position (1 = best)
- `score`: first-stage retrieval score
- `run_name`: run identifier ( `m3`)

3) Document texts (JSONL)  
Files under `M3_DOC_DIR/`, one JSON per line:
```json
{"doc_id": "...", "text": "..."}
```

## Project Structure

```text
reranker llm/
├─ TREC_DIR/                 # first-stage runs (.trec)
├─ M3_DOC_DIR/               # doc texts (.docs.jsonl)
├─ mlqa/                     # local MLQA saved by download_mlqa_local.py
├─ RERANK_INPUT_DIR/         # produced by read_data.py
├─ models/                   # local HF model folders (not recommended to commit)
├─ download_mlqa_local.py
├─ read_data.py
├─ pairwise_rerank_deepseek.py
├─ pairwise_rerank_gemma.py
├─ pairwise_rerank_llama.py
├─ pairwise_rerank_Mistral.py
├─ pairwise_rerank_qwen.py
├─ pairwise_rerank_yi.py
└─ evaluation.py
```

## Requirements
- Python 3.8+ (recommended)
- Main dependencies: datasets, transformers, llmrankers

pip install datasets transformers llmrankers tqdm

## Local Models
Each reranker script expects a local model folder under models/

```text
models/deepseek-llm-7b-chat/
models/gemma-7b-it/
models/Meta-Llama-3.1-8B-Instruct/
models/Mistral-7B-Instruct-v0.2/
models/Qwen2.5-7B-Instruct/
models/Yi-6B-Chat/
```

## Reproduce

Step 1: Download MLQA locally
python download_mlqa_local.py

Step 2: Build reranking inputs
python read_data.py

This reads:
TREC_DIR/*.trec
M3_DOC_DIR/*.docs.jsonl
mlqa/ (local MLQA)
writes:
RERANK_INPUT_DIR/*.rerank_input.jsonl

Step 3: Run pairwise reranking (LLMs)
python pairwise_rerank_deepseek.py
python pairwise_rerank_gemma.py
python pairwise_rerank_llama.py
python pairwise_rerank_Mistral.py
python pairwise_rerank_qwen.py
python pairwise_rerank_yi.py

Each model script reads:
RERANK_INPUT_DIR/*.rerank_input.jsonl.
writes:
Output files are saved under each model’s output folder (e.g., `m3-test-pairwise-deepseek/`), each line follows the standard TREC run format:

```text
qid Q0 doc_id rank score run_tag
```

Step 4: Evaluate
python evaluation.py

## Input Format (rerank_input.jsonl)
Files under RERANK_INPUT_DIR/, each line is a JSON object:
```json
{
  "qid": "...",
  "query_lang": "...",
  "context_lang": "...",
  "question": "...",
  "candidates": [
    {
      "doc_id": "...",
      "doc_lang": "...",
      "text": "...",
      "rank": 1,
      "score": 0.12
    }
  ]
}
```
## Output Format (TREC run)
Output files are saved under each model’s output folder, each line:
```json
qid Q0 doc_id rank score run_tag
```




