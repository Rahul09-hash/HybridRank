import hashlib
import html
import random
import sqlite3
import unicodedata
from pathlib import Path


def clean(text):
    text = unicodedata.normalize("NFKC", html.unescape(text))
    return " ".join(text.lower().split())


def demo():
    topics = "coffee tea rice bread fish beans pasta soup cake potatoes apples corn".split()
    actions = "cook freeze buy store grow dry prepare serve reheat preserve".split()
    places = ["at home", "outdoors", "in winter", "in summer"]
    rows = [(a, t, p) for a in actions for t in topics for p in places]
    with open("run/docs.tsv", "w") as docs, open("run/train.tsv", "w") as train, open("run/test.tsv", "w") as test:
        for i, (action, topic, place) in enumerate(rows):
            print(i, f"learn to {action} fresh {topic} {place} with simple steps", sep="\t", file=docs)
            print(i, f"how to {action} {topic} {place}", i, sep="\t", file=test if i % 7 == 0 else train)


def prepare(folder):
    if not folder:
        demo()
    else:
        root = Path(folder)
        required = set()
        for split, output in [("train", "train"), ("dev.small", "test")]:
            labels = {}
            with (root / f"qrels.{split}.tsv").open() as f:
                for line in f:
                    q, _, d, rel = line.split()
                    required.add(int(d))
                    if int(rel) > 0:
                        labels.setdefault(q, []).append(d)
            with (root / f"queries.{split}.tsv").open(encoding="utf8") as f, open(f"run/{output}.tsv", "w", encoding="utf8") as out:
                for line in f:
                    q, text = line.split("\t", 1)
                    if q in labels:
                        print(q, clean(text), ",".join(labels[q]), sep="\t", file=out)
        rng = random.Random(42)
        sample = []
        count = 0
        with (root / "collection.tsv").open(encoding="utf8") as f:
            for line in f:
                d = int(line.split("\t", 1)[0])
                if d in required:
                    continue
                count += 1
                if count <= 2000000:
                    sample.append(d)
                else:
                    j = rng.randrange(count)
                    if j < len(sample):
                        sample[j] = d
        keep = required.union(sample)
        with (root / "collection.tsv").open(encoding="utf8") as f, open("run/docs.tsv", "w", encoding="utf8") as out:
            for line in f:
                d, text = line.split("\t", 1)
                if int(d) in keep:
                    print(d, clean(text), sep="\t", file=out)
                    keep.remove(int(d))
        if keep:
            raise ValueError("Missing passages referenced by qrels")

    db = sqlite3.connect("run/hashes.db")
    db.execute("drop table if exists docs")
    db.execute("create table docs (hash text, id integer)")
    with open("run/docs.tsv", encoding="utf8") as f:
        for line in f:
            d, text = line.rstrip("\n").split("\t")
            db.execute("insert into docs values (?,?)", (hashlib.sha256(text.encode()).hexdigest(), d))
    db.commit()
    with open("run/duplicates.tsv", "w") as out:
        for row in db.execute("select hash, group_concat(id) from docs group by hash having count(*)>1"):
            print(*row, sep="\t", file=out)
    db.close()
