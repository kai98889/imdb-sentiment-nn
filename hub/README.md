---
language:
- en
pipeline_tag: text-classification
tags:
- imdb
- sentiment-analysis
- pytorch
---

# IMDb Sentiment Classifier

A small TF-IDF and feedforward PyTorch model for positive or negative English movie reviews. It was trained on the course IMDb sample. The workflow reports held-out accuracy, macro F1, and the majority baseline in **metrics.json**. This small, balanced educational dataset does not establish performance on other domains or on mixed and sarcastic reviews.

Download the repository and use Python 3.12 with **requirements.txt**. Then run:

    python predict.py "The performances were wonderful." --model-dir .

The model is used by the included Python script, and its output score is not calibrated. Only open model and vectorizer artifacts that you trust.
