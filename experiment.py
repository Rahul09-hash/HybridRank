import json
import random
import subprocess
import sys
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
from prepare import clean
from train import split, train, exe
from evaluate import run, tune, failures, paired

folder = Path("results/marco_sample")


def sample(name, count, seen):
    rng = random.Random(2026)
    rows = []
    valid = 0
    with pq.ParquetFile(f"data/{name}.parquet") as source:
        for batch in source.iter_batches(512, columns=["query", "passages", "query_id"]):
            for row in batch.to_pylist():
                text = clean(row["query"])
                passages = row["passages"]
                if not text or text in seen or 1 not in passages["is_selected"]:
                    continue
                seen.add(text)
                valid += 1
                if len(rows) < count:
                    rows.append(row)
                else:
                    pos = rng.randrange(valid)
                    if pos < count:
                        rows[pos] = row
    assert len(rows) == count
    return rows


def corpus():
    docs = {}
    seen = set()
    for source, dest, count in [("train", "train", 2500), ("validation", "test", 600)]:
        rows = sample(source, count, seen)
        with open(f"run/{dest}.tsv", "w", encoding="utf8") as out:
            for row in rows:
                p = row["passages"]
                relevant = set()
                for passage, label in zip(p["passage_text"], p["is_selected"]):
                    text = clean(passage)
                    if not text:
                        continue
                    doc = docs.setdefault(text, len(docs))
                    if label == 1:
                        relevant.add(doc)
                if relevant:
                    print(row["query_id"], clean(row["query"]), ",".join(map(str, sorted(relevant))),
                          sep="\t", file=out)
    with open("run/docs.tsv", "w", encoding="utf8") as out:
        for passage, doc in docs.items():
            print(doc, passage, sep="\t", file=out)
    split()
    return len(docs)


def benchmark(settings, n):
    rows, scores, ranks = [], {}, {}
    for method in ["daat", "bmw", "dense", "rrf", "linear", "rank"]:
        for threads in ([1, 4, 8] if method == "rank" else [4]):
            row, values, ids = run(method, settings, "test", 100, threads, 50)
            rows.append(row)
            scores[method] = values
            ranks[method] = ids
            print(method, threads, row["mrr10"], row["total_p95"], flush=True)
    assert ranks["daat"] == ranks["bmw"]
    np.savez(folder / "per_query.npz", **scores)
    for row in rows:
        for ref in ["bmw", "dense", "rrf"]:
            row["p_vs_" + ref] = paired(scores[row["method"]][:, 0], scores[ref][:, 0])
    failures(folder, ranks["rrf"], ranks["rank"])
    pd.DataFrame(rows).assign(passages=n, queries=len(ranks["rank"])).to_csv(folder / "test.csv", index=False)


if __name__ == "__main__":
    folder.mkdir(parents=True, exist_ok=True)
    if "--benchmark-only" in sys.argv:
        info = json.loads((folder / "training.json").read_text())
        benchmark(info["settings"], info["passages"])
    else:
        n = corpus()
        print(n, "unique passages", flush=True)
        subprocess.run([sys.executable, "encoder.py"], check=True)
        subprocess.run([exe, "build", "0.9", "0.4"], check=True)
        subprocess.run([exe, "verify"], check=True)
        settings = tune(folder, n)
        stats = train(settings)
        stats.update(settings=settings, passages=n, graph_bytes=Path("run/graph.bin").stat().st_size,
                     matched_random_queries=1000)
        Path("run/settings.json").write_text(json.dumps(settings))
        (folder / "training.json").write_text(json.dumps(stats, indent=2))
        print(stats, flush=True)
        benchmark(settings, n)
