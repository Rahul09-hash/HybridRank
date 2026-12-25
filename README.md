# Hybrid passage search

See [EXPERIMENTS.md](EXPERIMENTS.md) for the MS MARCO sample, baseline comparisons and reproduction commands.

A C++20 program combines a compressed BM25 index with MiniLM and HNSW, then reranks candidates with a LambdaMART model. Python prepares data, trains the model and summarizes the C++ timings.

## Run on Windows

In this workspace the local environment is ready. Run the first command from this project's directory. The second command checks the pipeline after the first build.

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe test_pipeline.py
```

## Set up a fresh copy

Use Python 3.11 and CMake, Visual Studio Build Tools 2022 with Desktop development with C++, and an AVX2 processor. Open PowerShell in this folder. The first setup needs internet access.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The default run uses generated data. See `results/demo` for measured outputs. Real data goes in a separate results folder. Files in `run` are rebuilt, so run only one experiment in this folder at a time.

The first build fetches pinned HNSW and ONNX Runtime headers and downloads MiniLM if missing. For a machine with a cached model and no Hugging Face connection set `$env:HF_HUB_OFFLINE='1'`. The demo builds 480 passages about food preparation. Try a query after training.

```powershell
.\.venv\Scripts\python.exe main.py --query "how to freeze rice at home"
```

The Python command prints the top ten passages. It scans the text file to display them. The native benchmark measures retrieval through reranking and excludes this display step.

## Run MS MARCO Passage Ranking v1

Put the following extracted files in a single directory.

- collection.tsv
- queries.train.tsv and qrels.train.tsv
- queries.dev.small.tsv and qrels.dev.small.tsv

```powershell
.\.venv\Scripts\python.exe main.py --marco "D:\data\marco"
```

The sampler keeps every judged passage and up to two million uniform distractors. The resulting collection size is recorded in the reports. For 2.5 million passages the normalized float vectors require 3.84 GB on disk. HNSW stores its own copy and graph links. Only the graph copy is loaded for search. Allow additional space for the index, metadata and training pairs. Training and index construction may need more RAM than serving. Check available disk space before using the real corpus.

## Source map

- `prepare.py` normalizes passages, records hashes and writes query files. The split uses training IDs only. Dev judgments preserve required documents during corpus sampling.
- `encoder.py` embeds documents in batches on CUDA when available and exports the query encoder. C++ uses lowercase words and greedy WordPiece. Punctuation stripping and Unicode handling differ from the full Python tokenizer.
- `index.h` builds VByte postings in 128-entry blocks. The reader maps postings and token IDs. It skips an interval when the sum of applicable block bounds is strictly below the heap threshold. Each block is decoded and checked during construction.
- `neural.h` runs ONNX and builds HNSW. `features.h` combines the top 500 hits from each retriever. The PDF names 19 signals despite specifying 18 dimensions. The model uses all 19 in this order.

| Columns | Signals |
| --- | --- |
| 1–5 | BM25, standardized BM25, cosine, standardized cosine, RRF |
| 6–9 | Lexical rank, dense rank, absolute rank difference, both lists |
| 10–14 | Coverage, IDF coverage, bigrams, normalized first offset, minimum span |
| 15–19 | Query length, passage length, length ratio, mean IDF, maximum IDF |

- `train.py` drops training queries without a positive in the RRF top 100. It selects tree settings by validation NDCG and compares 10,000 predictions with native ONNX Runtime.
- `evaluate.py` chooses fusion weights and search effort on validation. BM25 uses fixed k1 0.9 and b 0.4. Final ranking reranks RRF. The labeled test sweep is diagnostic only. HNSW internally uses at least as many neighbors as requested, so ef settings below 500 can have identical behavior.

## Verify and interpret

```powershell
.\build\search.exe verify
.\build\search.exe rank run/test.tsv 100 64 60 0.5 4 500
```

The first command checks exact agreement with exhaustive scoring on 1,000 random queries. The second accepts depth, ef, RRF constant, linear weight, thread count and warmup count. It prints QPS followed by per-query timings in milliseconds and passage IDs. The demo uses five warmups and the real run uses 500.

Inspect `training.json`, `validation.csv`, `test.csv`, `sweep.csv`, `pareto.png` and `failures.csv` under results. P-values use 10,000 paired MRR resamples. Failure categories are review suggestions. A header-only file means no eligible demotions. The native timers include encoder inference in dense time and fusion in Stage 1. Workers share ONNX sessions with one internal thread each. The latency breakdown uses wall clocks. External sampling and large-corpus acceptance tests remain separate work.
