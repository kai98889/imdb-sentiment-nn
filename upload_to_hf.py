import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi


if __name__ == "__main__":
    token = os.environ.get("HF_TOKEN")
    repo_id = os.environ.get("HF_REPO_ID")
    if not token or not repo_id:
        raise SystemExit("Configure the GitHub Actions HF_TOKEN secret and HF_REPO_ID variable.")
    root = Path(__file__).resolve().parent
    artifacts = ["model.pt", "vectorizer.pkl", "config.json", "metrics.json"]
    code = ["predict.py", "network.py", "requirements.txt"]
    with TemporaryDirectory() as staging:
        folder = Path(staging)
        for filename in artifacts:
            shutil.copy2(root / "model" / filename, folder / filename)
        for filename in code:
            shutil.copy2(root / filename, folder / filename)
        shutil.copy2(root / "hub/README.md", folder / "README.md")
        api = HfApi(token=token)
        api.create_repo(repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=folder,
            repo_id=repo_id,
            repo_type="model",
            commit_message="Publish artifacts from GitHub Actions",
        )
    print(f"Published https://huggingface.co/{repo_id}")
