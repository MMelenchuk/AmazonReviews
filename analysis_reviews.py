import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from train import ROOT, OUT, load, tokens, restore, Reviews, epoch


def describe():
    rows = load("train")
    lengths = sorted(len(tokens(t)) for t, _ in rows)
    print("Квартили и 90-й процентиль:", [lengths[int(len(rows)*i)] for i in (.25,.5,.75,.9)])
    print("Длиннее 64:", sum(n > 64 for n in lengths))
    plt.hist(lengths, bins=50, color="steelblue")
    plt.axvline(64, color="black", linestyle="--")
    plt.xlabel("Длина отзыва, токенов")
    plt.ylabel("Число отзывов")
    plt.tight_layout()
    plt.savefig(ROOT / "length.png", dpi=180)
    plt.close()


def sensitivity():
    model, data = restore()
    rows = load("valid")
    results = {}
    for length in (32, 64):
        loader = DataLoader(Reviews(rows, data["vocab"], length), 128)
        results[length], _ = epoch(model, loader)
    (OUT / "length.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    torch.set_num_threads(4)
    describe()
    sensitivity()
