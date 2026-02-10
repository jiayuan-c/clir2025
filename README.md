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


