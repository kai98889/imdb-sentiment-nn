import html
import re

from torch import nn


def clean_review(text):
    return " ".join(re.sub(r"<[^>]*>", " ", html.unescape(text)).split())


def make_model(features, hidden):
    return nn.Sequential(nn.Linear(features, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, 1))
