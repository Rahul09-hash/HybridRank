import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train import exe, questions


def metrics(ids, labels):
    ranks = [i+1 for i, d in enumerate(ids) if d in labels]
    rr = 1/ranks[0] if ranks and ranks[0] <= 10 else 0
    dcg = sum(1/np.log2(r+1) for r in ranks if r <= 10)
    ideal = sum(1/np.log2(r+2) for r in range(min(10, len(labels))))
    return rr, dcg/ideal, sum(r <= 100 for r in ranks)/len(labels), len(ranks)/len(labels)


def run(method, settings, split="valid", depth=100, threads=1, warmup=0):
    path = f"run/{split}.tsv"
    labels = questions(path)
    cmd = [exe, method, path, str(depth), *settings, str(threads), str(warmup)]
    output = subprocess.check_output(cmd, text=True).splitlines()
    times, scores, ranked = [], [], {}
    for line in output[1:]:
        row = line.split()
        q = row[0]
        ids = list(map(int, row[8:]))
        ranked[q] = ids[:200]
        times.append(list(map(float, row[1:8])))
        scores.append(metrics(ids, labels[q][1]))
    assert len(ranked) == len(labels)
    scores = np.array(scores)
    row = dict(method=method, depth=depth, threads=threads, ef=settings[0],
               rrf=settings[1], alpha=settings[2], qps=float(output[0]))
    for name, value in zip(["mrr10", "ndcg10", "recall100", "recall1000"], scores.mean(0)):
        row[name] = value
    stages = ["tokens", "lexical", "dense", "features", "onnx", "stage1", "total"]
    for name, value in zip(stages, np.percentile(times, 95, axis=0)):
        row[name + "_p95"] = value
    row["p50"], row["p99"] = np.percentile(np.array(times)[:, -1], [50, 99])
    return row, scores, ranked


def paired(a, b):
    diff = a - b
    rng = np.random.default_rng(43)
    means = []
    for _ in range(100):
        indices = rng.integers(len(diff), size=(100, len(diff)))
        means.extend(diff[indices].mean(1))
    means = np.array(means)
    tails = min((means <= 0).sum(), (means >= 0).sum())
    return min(1., 2*(tails+1)/(len(means)+1))


def tune(folder, n):
    rows = []
    settings = ["64", "60", "0.5"]
    for method, column, options in [("dense", 0, ["16", "32", "64", "128"]),
                                     ("rrf", 1, ["60", "20", "100"]),
                                     ("linear", 2, ["0.5", "0.25", "0.75"])]:
        best = -1
        for option in options:
            trial = settings.copy()
            trial[column] = option
            row = run(method, trial)[0]
            rows.append(row)
            if row["recall100"] > best:
                best = row["recall100"]
                settings[column] = option
    rows.append(run("bmw", settings)[0])
    pd.DataFrame(rows).assign(passages=n).to_csv(folder / "validation.csv", index=False)
    return settings


def failures(folder, before, after):
    cases = []
    for q, (text, labels) in questions("run/test.tsv").items():
        for d in labels:
            if d in before[q] and d in after[q] and before[q].index(d) < after[q].index(d):
                cases.append(dict(query=text, doc=d, winner=after[q][0],
                                  old=before[q].index(d)+1, new=after[q].index(d)+1))
    np.random.default_rng(42).shuffle(cases)
    cases = cases[:25]
    needed = {row[key] for row in cases for key in ["doc", "winner"]}
    docs = {}
    with open("run/docs.tsv", encoding="utf8") as f:
        for line in f:
            d, text = line.strip("\n").split("\t", 1)
            if int(d) in needed:
                docs[int(d)] = text
    for row in cases:
        query = set(row["query"].split())
        positive = docs[row["doc"]].split()
        winner = docs[row["winner"]].split()
        reason = "inspect relevance judgments"
        if len(winner) < len(positive)/2:
            reason = "possible short passage bias"
        elif len(query.intersection(winner)) > len(query.intersection(positive)):
            reason = "possible lexical overfit"
        elif not query.intersection(positive):
            reason = "vocabulary mismatch"
        row.update(hypothesis=reason, relevant=" ".join(positive), top=" ".join(winner))
    pd.DataFrame(cases, columns=["query", "doc", "winner", "old", "new", "hypothesis", "relevant", "top"]).to_csv(folder / "failures.csv", index=False)


def evaluate(folder, settings, n, demo):
    rows, scores, rankings = [], {}, {}
    warmup = 5 if demo else 500
    for method in ["daat", "bmw", "dense", "rrf", "linear", "rank"]:
        print("Benchmarking", method, flush=True)
        for threads in [1, 4, 8]:
            row, values, ids = run(method, settings, "test", 100, threads, warmup)
            rows.append(row)
            scores[method] = values
            rankings[method] = ids
    assert rankings["daat"] == rankings["bmw"]
    for row in rows:
        row["p_vs_bm25"] = paired(scores[row["method"]][:, 0], scores["bmw"][:, 0])
        row["p_vs_dense"] = paired(scores[row["method"]][:, 0], scores["dense"][:, 0])
    pd.DataFrame(rows).assign(passages=n).to_csv(folder / "test.csv", index=False)
    failures(folder, rankings["rrf"], rankings["rank"])
    sweep = []
    for ef in ["16", "32", "64", "128"]:
        print("Sweep ef =", ef, flush=True)
        for k in [20, 50, 100, 200]:
            sweep.append(run("rank", [ef, *settings[1:]], "test", k, 1, warmup)[0])
    df = pd.DataFrame(sweep).assign(passages=n)
    df.to_csv(folder / "sweep.csv", index=False)
    for ef, group in df.groupby("ef"):
        plt.scatter(group.total_p95, group.mrr10, label=f"ef={ef}")
    frontier = df.sort_values("total_p95")
    plt.step(frontier.total_p95, frontier.mrr10.cummax(), where="post", color="gray")
    plt.xlabel("C++ p95 latency (ms)")
    plt.ylabel("MRR@10")
    plt.title(f"{n:,} passages")
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / "pareto.png")
    plt.close()
