# IMDb Sentiment Classifier

A feedforward PyTorch classifier trained on the course's 500-review IMDb dataset. The model uses word and bigram TF-IDF features learned from the training partition. An 80/20 stratified split with seed 42 provides a held-out test set. Metrics include accuracy, macro F1, and a majority-class baseline.

The local verification run found 499 distinct reviews after cleaning. With 399 training and 100 test reviews, it obtained 85.0% test accuracy and 0.850 macro F1. The majority-class baseline was 50.0%. The publication workflow trains its own model and records its own metrics.

## GitHub Actions

On pushes to **main** or **master**, Actions downloads the course CSV, trains the model, checks that it can reload the artifacts for inference, and saves four files as a workflow artifact: **model.pt**, **vectorizer.pkl**, **config.json**, and **metrics.json**.

After setting the **HF_TOKEN** repository secret and **HF_REPO_ID** repository variable (in the form **username/imdb-sentiment-nn**), rerun the workflow from **Actions → Train and publish IMDb model → Run workflow**. The publish job creates the model repository if needed and uploads the artifacts and model card through GitHub Actions. Use a write token that can access the intended Hugging Face model repository.

The workflow also accepts the existing **ACTT** repository secret as a fallback. The publisher verifies that the authenticated Hugging Face account matches the configured repository owner before uploading.

For local checks, use Python 3.12 and install **requirements.txt**. Run the following from the project root:

    python data/fetch.py
    python train.py
    python predict.py "The performances were wonderful."

Use the workflow for publishing. For inference, only load a vectorizer from a trusted training run.

[Course task](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/master/session-3/practice-huggingface-with-github-ci-cd.md)
