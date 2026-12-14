import csv
import hashlib
import io
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 42


def tokens(review):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+|[!?]", review.lower())


def prepare():
    groups = [[], []]
    counts = Counter()
    seen = set()
    with zipfile.ZipFile(ROOT / "archive.zip") as archive:
        with archive.open("amazon_reviews.csv") as data:
            for row in csv.DictReader(io.TextIOWrapper(data, encoding="utf-8-sig")):
                review = row["Review"].strip()
                label = row["Label"]
                counts["total"] += 1
                if not review or label not in ("0", "1"):
                    counts["missing"] += 1
                    continue
                counts[label] += 1
                words = tokens(review)
                if not words:
                    counts["empty"] += 1
                    continue
                key = hashlib.sha256(" ".join(words).encode()).digest()
                if key in seen:
                    counts["duplicates"] += 1
                    continue
                seen.add(key)
                groups[int(label)].append(review)
    rng = random.Random(SEED)
    parts = {"train": [], "valid": [], "test": []}
    for label, group in enumerate(groups):
        rng.shuffle(group)
        counts[f"clean_{label}"] = len(group)
        a = int(len(group) * 0.8)
        b = int(len(group) * 0.9)
        for name, rows in zip(parts, (group[:a], group[a:b], group[b:])):
            parts[name].extend((text, label) for text in rows)
    for name, rows in parts.items():
        rng.shuffle(rows)
        with (ROOT / (name + ".json")).open("w", encoding="utf8") as file:
            json.dump(rows, file)
    print(counts)
    (ROOT / "stats.json").write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    prepare()

