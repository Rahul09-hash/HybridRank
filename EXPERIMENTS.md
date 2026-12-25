# Search experiment on MS MARCO v1.1

**Measured live result**  The top-ten GPU variant processed 600 queries after 50 warmups with a median of 31.77 ms, p95 of 40.57 ms and p99 of 45.41 ms. Throughput was 31.0 queries/s with one request at a time. The measured path includes C++ retrieval, process communication and Python GPU reranking. The saved ranking metrics matched on every query. The 50 ms target was met on this sample, with full-corpus and concurrent GPU latency still unverified.

The native ranking model improved over BM25, but did not measurably outperform dense retrieval. A separate GPU cross-encoder improved ranking on this sample. See `results/marco_sample` for the measured tables, saved scores and failure examples.

## Data and protocol

We used [Microsoft’s MS MARCO v1.1](https://huggingface.co/datasets/microsoft/ms_marco) passage selections. Reservoir sampling with seed 2026 selected 2,500 distinct labeled training queries and 600 validation-file queries for held-out evaluation. Texts repeated in the training query pool were excluded from evaluation. We combined all supplied passages for these queries and collapsed exact normalized duplicates into a 25,281-passage collection. Positive labels come from is_selected. Unselected passages can still be relevant.

This task uses a smaller and easier candidate collection than the passage-ranking v1 benchmark. It should not be compared directly to leaderboard scores. The held-out queries were not used for LambdaMART fitting. Of 2,250 fit queries, nine had no positive in the RRF top 100. The ranker trained on 224,100 retrieved pairs and used the remaining 250 training queries for validation. Candidate recall saturated on validation, so several fusion settings tied.

## Ranking

| System | MRR@10 | NDCG@10 | Four-thread native p95, ms |
|---|---:|---:|---:|
| Exhaustive BM25 | 0.4035 | 0.4954 | 5.49 |
| Block-pruned BM25 | 0.4035 | 0.4954 | 6.17 |
| Dense MiniLM | 0.5563 | 0.6540 | 22.69 |
| Reciprocal rank fusion | 0.5096 | 0.6084 | 20.72 |
| Convex fusion | 0.5252 | 0.6262 | 19.51 |
| Fusion + LambdaMART | 0.5579 | 0.6545 | 20.77 |
| Fusion + cross-encoder, top 20 | 0.6390 | 0.7180 | — |
| Fusion + cross-encoder, top 10 | 0.6368 | 0.7095 | — |

Paired two-sided tests use 10,000 query resamples and a finite-sample correction. LambdaMART beat BM25 (p = 0.0002) and tied dense within uncertainty (p = 0.866). The C++ model and Python agreed within 6.30e-7 on 10,000 pairs. Exhaustive and block-pruned rankings agreed on 1,000 randomized checks and the held-out top 200. The block pruning overhead outweighed its savings at this size. Four-thread native rank throughput was 259 queries/s. Other jobs were running on the laptop, so these are indicative timings.

## Follow-up using a cross-encoder

We explored [MS MARCO MiniLM L6 v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) after seeing the original results. It scores query and passage together. Both variants beat the saved dense scores at paired p = 0.0002. The 20-passage float32 variant had 73.23 ms p95 for the GPU rerank step. The 10-passage float16 variant had 23.97 ms for that step on an RTX 2050. The changes were tested together, so their individual contributions cannot be isolated.

The follow-up reused the 600 queries. The checkpoint was trained externally on MS MARCO, and overlap with these v1.1 questions has not been ruled out. Treat these results as exploratory. The GPU path mixes Python and native code and is separate from the standalone C++ benchmark.

## Reproduce from this directory

Use the Python, CMake and Visual Studio setup in README.md. Run the default demo once to build the executable. If an older binary is present, rebuild it before using the streaming command. The main experiment replaces the demo index in run.

```powershell
New-Item -ItemType Directory -Force data
curl.exe -fL --retry 3 -o data/train.parquet https://huggingface.co/datasets/microsoft/ms_marco/resolve/main/v1.1/train-00000-of-00001.parquet
curl.exe -fL --retry 3 -o data/validation.parquet https://huggingface.co/datasets/microsoft/ms_marco/resolve/main/v1.1/validation-00000-of-00001.parquet
.\.venv\Scripts\python.exe experiment.py
.\.venv\Scripts\python.exe download.py
.\.venv\Scripts\python.exe cross_encoder.py
.\.venv\Scripts\python.exe cross_encoder.py --fast
.\.venv\Scripts\python.exe cross_encoder.py --fast --live
.\.venv\Scripts\python.exe cross_encoder.py --fast --query "what is the difference between managing and leading"
```

The live check sends each query to a persistent C++ RRF process, fetches the texts from memory, tokenizes, scores and sorts the top ten on the Python GPU path. It checks each query’s reciprocal rank and NDCG against the saved fast run. The clock excludes application startup and formatting the displayed passages.
