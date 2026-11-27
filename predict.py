import argparse
import json
import pickle
from pathlib import Path

import torch

from network import clean_review, make_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify an IMDb-style movie review.")
    parser.add_argument("review")
    parser.add_argument("--model-dir", type=Path, default=Path("model"))
    args = parser.parse_args()
    review = clean_review(args.review)
    if not review:
        parser.error("Provide a nonempty review.")
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    model = make_model(config["features"], config["hidden"])
    weights = torch.load(args.model_dir / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    with (args.model_dir / "vectorizer.pkl").open("rb") as file:
        vectorizer = pickle.load(file)  # Use a vectorizer produced by a trusted training run.
    features = torch.from_numpy(vectorizer.transform([review]).toarray())
    with torch.inference_mode():
        positive_score = torch.sigmoid(model(features)).item()
    label = config["labels"][int(positive_score >= 0.5)]
    print(json.dumps({"label": label, "positive_score": round(positive_score, 4)}))
