import subprocess
import numpy as np
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType
from lightgbm import LGBMRanker

exe = "build/search.exe"


def questions(path):
    result = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            qid, text, labels = line.strip().split("\t")
            result[qid] = (text, set(map(int, labels.split(","))))
    return result


def split():
    queries = questions("run/train.tsv")
    keys = np.random.default_rng(42).permutation(list(queries))
    cut = int(len(keys)*.9)
    for name, part in [("fit", keys[:cut]), ("valid", keys[cut:])]:
        with open(f"run/{name}.tsv", "w", encoding="utf8") as f:
            for qid in part:
                text, labels = queries[qid]
                print(qid, text, ",".join(map(str, labels)), sep="\t", file=f)


def mine(name, settings):
    path = f"run/{name}.tsv"
    queries = questions(path)
    cmd = [exe, "mine", path, "100", *settings, "1", "0"]
    with open("run/groups.txt", "w") as out:
        subprocess.run(cmd, stdout=out, check=True)
    dtype = [("doc", "i4"), ("features", "f4", 19)]
    pairs = np.memmap("run/pairs.bin", mode="r", dtype=dtype)
    x = np.memmap(f"run/{name}.bin", dtype="f", mode="w+", shape=(len(pairs), 19))
    y = np.empty(len(pairs), dtype="int32")
    groups = []
    offset = used = 0
    with open("run/groups.txt") as f:
        for line in f:
            qid, count = line.split()
            n = int(count)
            batch = pairs[offset:offset+n]
            offset += n
            labels = [int(d in queries[qid][1]) for d in batch["doc"]]
            if name == "fit" and not any(labels):
                continue
            x[used:used+n] = batch["features"]
            y[used:used+n] = labels
            groups.append(n)
            used += n
    if not used:
        raise ValueError("No retrieved positives")
    return x[:used], y[:used], groups, len(queries)-len(groups)


def train(settings):
    valid, labels, sizes, _ = mine("valid", settings)
    x, y, groups, dropped = mine("fit", settings)
    best = -1
    for trees, depth in [(30, 4), (60, 6)]:
        model = LGBMRanker(objective="lambdarank", n_estimators=trees, max_depth=depth,
                           num_leaves=2**depth-1, n_jobs=4, random_state=42, verbosity=-1)
        model.fit(x, y, group=groups, eval_set=[(valid, labels)], eval_group=[sizes], eval_at=[10])
        score = model.best_score_["valid_0"]["ndcg@10"]
        if score > best:
            best, winner = score, model
    winner.booster_.save_model("run/model.txt")
    onnx = onnxmltools.convert_lightgbm(winner, initial_types=[("features", FloatTensorType([None, 19]))],
                                        target_opset=15)
    onnxmltools.utils.save_model(onnx, "run/ranker.onnx")
    rng = np.random.default_rng(53)
    check = x[rng.choice(len(x), 10000, replace=len(x)<10000)]
    check.tofile("run/check.bin")
    subprocess.run([exe, "parity"], check=True)
    error = np.max(np.abs(winner.predict(check) - np.fromfile("run/pred.bin", dtype="f")))
    assert error < 1e-5, error
    return dict(groups=len(groups), dropped=dropped, pairs=len(x), parity_error=error,
                validation_ndcg=best, trees=winner.n_estimators, depth=winner.max_depth)
