import argparse
import json
import subprocess
import sys
from pathlib import Path
from prepare import prepare
from train import split, train, exe
from evaluate import tune, evaluate


def build():
    subprocess.run([sys.executable, "setup.py"], check=True)
    subprocess.run(["cmake", "-S", ".", "-B", "build/msvc", "-G", "Visual Studio 17 2022", "-A", "x64"], check=True)
    subprocess.run(["cmake", "--build", "build/msvc", "--config", "Release"], check=True)


def search(text):
    Path("run/query.tsv").write_text("0\t" + text + "\n", encoding="utf8")
    settings = json.loads(Path("run/settings.json").read_text())
    cmd = [exe, "rank", "run/query.tsv", "100", *settings, "1", "0"]
    line = subprocess.check_output(cmd, text=True).splitlines()[1]
    ids = line.split()[8:18]
    passages = {}
    with open("run/docs.tsv", encoding="utf8") as f:
        for line in f:
            d, passage = line.rstrip("\n").split("\t", 1)
            if d in ids:
                passages[d] = passage
            if len(passages) == len(ids):
                break
    for i, d in enumerate(ids, 1):
        print(i, d, passages[d])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--marco")
    parser.add_argument("--query")
    args = parser.parse_args()
    if args.query:
        search(args.query)
        return
    folder = Path("results/marco" if args.marco else "results/demo")
    folder.mkdir(exist_ok=True, parents=True)
    Path("run").mkdir(exist_ok=True)
    build()
    prepare(args.marco)
    split()
    subprocess.run([sys.executable, "encoder.py"], check=True)
    subprocess.run([exe, "build", "0.9", "0.4"], check=True)
    subprocess.run([exe, "verify"], check=True)
    with open("run/meta.txt") as f:
        n = sum(1 for _ in f)
    settings = tune(folder, n)
    Path("run/settings.json").write_text(json.dumps(settings))
    stats = train(settings)
    stats.update(passages=n, vector_bytes=n*384*4, graph_bytes=Path("run/graph.bin").stat().st_size,
                 matched_random_queries=1000, settings=settings)
    (folder / "training.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)
    evaluate(folder, settings, n, not args.marco)
    print(folder)


if __name__ == "__main__":
    main()
