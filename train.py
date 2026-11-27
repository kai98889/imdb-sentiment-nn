import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn

from network import clean_review, make_model


def load_reviews(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"text", "label"}.issubset(rows.fieldnames or []):
            raise ValueError("Expected the course CSV columns 'text' and 'label'.")
        by_text = {}
        for row in rows:
            text = clean_review(row["text"])
            label = int(row["label"])
            if not text or label not in (0, 1):
                raise ValueError("Expected nonempty reviews with binary labels.")
            key = text.casefold()
            if key in by_text and by_text[key][1] != label:
                raise ValueError("A duplicate review has conflicting labels.")
            by_text.setdefault(key, (text, label))
    texts, labels = zip(*by_text.values())
    return texts, np.array(labels, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description="Train a TF-IDF feedforward sentiment classifier.")
    parser.add_argument("--data", type=Path, default=Path("data/imdb_top_500.csv"))
    parser.add_argument("--output", type=Path, default=Path("model"))
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    seed, hidden, batch_size = 42, 32, 32
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    texts, labels = load_reviews(args.data)
    train_texts, test_texts, train_y, test_y = train_test_split(
        texts, labels, test_size=0.2, random_state=seed, stratify=labels
    )
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, dtype=np.float32)
    train_x = torch.from_numpy(vectorizer.fit_transform(train_texts).toarray())
    test_x = torch.from_numpy(vectorizer.transform(test_texts).toarray())
    target = torch.from_numpy(train_y.astype(np.float32))

    model = make_model(train_x.shape[1], hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(args.epochs):
        for batch in torch.randperm(len(target)).split(batch_size):
            logits = model(train_x[batch]).squeeze(1)
            loss = criterion(logits, target[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        predicted = (model(test_x).squeeze(1) >= 0).numpy().astype(int)
    majority_class = int(np.bincount(train_y).argmax())
    metrics = {
        "train_reviews": len(train_y),
        "test_reviews": len(test_y),
        "accuracy": float(accuracy_score(test_y, predicted)),
        "macro_f1": float(f1_score(test_y, predicted, average="macro")),
        "majority_baseline_accuracy": float(np.mean(test_y == majority_class)),
    }
    config = {
        "features": train_x.shape[1],
        "hidden": hidden,
        "seed": seed,
        "epochs": args.epochs,
        "labels": ["negative", "positive"],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output / "model.pt")
    with (args.output / "vectorizer.pkl").open("wb") as file:
        pickle.dump(vectorizer, file, protocol=5)
    for filename, content in [("config.json", config), ("metrics.json", metrics)]:
        (args.output / filename).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
