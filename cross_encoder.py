import json
import argparse
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from evaluate import run, metrics, paired
from train import questions, exe
from download import folder, revision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--query")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.live and (not args.fast or args.query):
        parser.error("Use --live with --fast and no query")
    out = Path("results/marco_sample")
    settings = json.loads((out / "training.json").read_text())["settings"]
    if args.query:
        text = " ".join(args.query.split())
        Path("run/query.tsv").write_text(f"0\t{text}\t-1\n", encoding="utf8")
        queries = questions("run/query.tsv")
        _, _, ranked = run("rrf", settings, "query")
    else:
        queries = questions("run/test.tsv")
        prior = np.load(out / "per_query.npz")
        if not args.live:
            _, baseline, ranked = run("rrf", settings, "test", threads=4)
            np.testing.assert_allclose(baseline, prior["rrf"])
    docs = {}
    with open("run/docs.tsv", encoding="utf8") as f:
        for line in f:
            key, passage = line.rstrip().split("\t", 1)
            docs[int(key)] = passage
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder).to(device).eval()
    scores, times = [], []
    depth = 10 if args.fast else 20
    if args.fast and device == "cuda":
        model.half()
    if args.live:
        cmd = [exe, "rrf", "-", str(depth), *settings, "1", "0"]
        process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   text=True, encoding="utf8")
        order = list(queries)
        order = order[:50] + order
    else:
        order = list(ranked)
    with torch.inference_mode():
        for i, qid in enumerate(order):
            query, truth = queries[qid]
            start = time.perf_counter()
            if args.live:
                process.stdin.write(query + "\n")
                process.stdin.flush()
                ids = list(map(int, process.stdout.readline().split()))
                assert len(ids) == depth
            else:
                ids = ranked[qid]
            batch = tokenizer([query]*depth, [docs[d] for d in ids[:depth]], padding=True,
                              truncation=True, max_length=256, return_tensors="pt")
            values = model(**batch.to(device)).logits.flatten().cpu().numpy()
            ordered = [ids[i] for i in np.argsort(-values)] + ids[depth:]
            if args.live and i < 50:
                continue
            times.append(1000*(time.perf_counter()-start))
            if args.query:
                for i, doc in enumerate(ordered[:10], 1):
                    print(i, doc, docs[doc])
                return
            scores.append(metrics(ordered, truth)[:2])
    scores = np.array(scores)
    if args.live:
        process.stdin.close()
        assert process.wait() == 0
        np.testing.assert_allclose(scores, np.load(out / "cross_fast.npy"))
        summary = dict(queries=len(times), warmup=50, passages=len(docs), device=device,
                       p50_ms=np.percentile(times, 50), p95_ms=np.percentile(times, 95),
                       p99_ms=np.percentile(times, 99), qps=1000/np.mean(times))
        (out / "live.json").write_text(json.dumps(summary, indent=2))
        print(summary)
        return
    stats = dict(queries=len(scores), passages=len(docs), device=device, depth=depth,
                 model_revision=revision, mrr10=scores[:, 0].mean(), ndcg10=scores[:, 1].mean(),
                 rerank_only_p95_ms=np.percentile(times[10:], 95))
    for method in ["bmw", "dense", "rrf", "rank"]:
        stats["p_vs_"+method] = paired(scores[:, 0], prior[method][:, 0])
    key = "cross_fast" if args.fast else "cross_encoder"
    np.save(out / (key + ".npy"), scores)
    (out / (key + ".json")).write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
