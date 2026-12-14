import argparse
import json
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from model import Classifier, Reviews, encode
from prepare import ROOT, SEED, tokens

CONFIGS = [
    ("Mean", 64, 0.0),
    ("CNN", 64, 0.0),
    ("LSTM", 64, 0.0),
    ("Transformer", 64, 0.0),
    ("CNN", 64, 0.3),
]
OUT = ROOT / "experiments"
LOSS = torch.nn.BCEWithLogitsLoss()


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))


def score(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    return dict(accuracy=accuracy_score(labels, predictions), precision=precision,
                recall=recall, f1=f1, matrix=confusion_matrix(labels, predictions).tolist())


def epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0
    predictions = []
    labels = []
    with torch.enable_grad() if training else torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss = LOSS(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            predictions.extend((logits.detach() >= 0).int().tolist())
            labels.extend(y.int().tolist())
    return dict(loss=loss_sum / len(labels), **score(labels, predictions)), predictions


def draw(history, name):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), constrained_layout=True)
    for axis, key in zip(axes, ["loss", "f1"]):
        for split, title in [("train", "Обучение"), ("valid", "Валидация")]:
            axis.plot(range(1, len(history)+1), [row[split][key] for row in history],
                      marker="o", label=title)
        axis.set(xlabel="Эпоха", ylabel=key.upper(), xticks=range(1, len(history)+1))
        axis.legend()
    fig.savefig(OUT / (name + ".png"), dpi=180)
    plt.close(fig)


def restore():
    data = torch.load(OUT / "best.pt", map_location="cpu", weights_only=True)
    model = Classifier(len(data["vocab"]) + 2, data["kind"], data["dropout"])
    model.load_state_dict(data["weights"])
    model.eval()
    return model, data


def train():
    OUT.mkdir(exist_ok=True)
    train_rows, valid_rows = load("train"), load("valid")
    counts = Counter(word for text, _ in train_rows for word in tokens(text))
    vocab = {word: i for i, (word, _) in enumerate(counts.most_common(10000), 2)}
    train_data = Reviews(train_rows, vocab, 64)
    valid_data = Reviews(valid_rows, vocab, 64)
    del train_rows, valid_rows
    results = []
    best = -1
    for index, (kind, length, dropout) in enumerate(CONFIGS):
        torch.manual_seed(SEED)
        name = f"E{index}"
        config = dict(name=name, kind=kind, length=length, dropout=dropout,
                      batch=128, seed=SEED, optimizer="Adam", lr=0.003, device="cpu")
        model = Classifier(len(vocab)+2, kind, dropout)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
        train_loader = DataLoader(train_data, 128, shuffle=True,
                                  generator=torch.Generator().manual_seed(SEED))
        valid_loader = DataLoader(valid_data, 128)
        history = []
        start = time.perf_counter()
        for number in range(1, 4):
            training, _ = epoch(model, train_loader, optimizer)
            valid, _ = epoch(model, valid_loader)
            elapsed = time.perf_counter() - start
            history.append(dict(train=training, valid=valid, seconds=elapsed))
            print(name, kind, number, round(valid["f1"], 4), round(elapsed, 1), flush=True)
            if valid["f1"] > best:
                best = valid["f1"]
                torch.save(dict(**config, epoch=number, vocab=vocab, weights=model.state_dict()),
                           OUT / "best.pt")
        results.append(dict(**config, parameters=sum(p.numel() for p in model.parameters()),
                            history=history))
        (OUT / "results.json").write_text(json.dumps(results, indent=2))
        draw(history, name)
    evaluate()


def evaluate():
    model, data = restore()
    rows = load("test")
    loader = DataLoader(Reviews(rows, data["vocab"], data["length"]), 128)
    scores, predicted = epoch(model, loader)
    errors = [dict(index=i, actual=y, predicted=p, text=text)
              for i, ((text, y), p) in enumerate(zip(rows, predicted)) if y != p]
    scores.update(name=data["name"], epoch=data["epoch"])
    print(scores)
    (OUT / "test_metrics.json").write_text(json.dumps(scores, indent=2))
    (ROOT / "errors.json").write_text(json.dumps(errors, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.predict:
        net, checkpoint = restore()
        ids = encode(args.predict, checkpoint["vocab"], checkpoint["length"])
        with torch.no_grad():
            print(torch.sigmoid(net(torch.tensor([ids]))).item())
    elif args.evaluate:
        evaluate()
    else:
        train()

