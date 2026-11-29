import os

DEFAULT_REPO = "Hitesh-Ka4/govschemes"

def get_schemes_dir():
    """Returns (folder_with_scheme_txt_files, version_label).

    Order:
      1. SCHEMES_DIR environment variable (a local folder, handy for offline work)
      2. the Hugging Face dataset HF_DATASET (default: Hitesh-Ka4/govschemes)
    A private dataset needs a login (hf auth login) or an HF_TOKEN environment variable.
    """
    local = os.environ.get("SCHEMES_DIR")
    if local:
        return local, "local:" + local

    repo = os.environ.get("HF_DATASET", DEFAULT_REPO)
    revision = os.environ.get("HF_DATASET_REVISION") or None   # optional: pin a commit or branch
    from huggingface_hub import snapshot_download
    kwargs = dict(repo_id=repo, repo_type="dataset", revision=revision, allow_patterns=["*.txt"])
    try:
        root = snapshot_download(**kwargs)
    except Exception as e:
        print(f"Could not reach Hugging Face ({e}). Trying the local cache...")
        root = snapshot_download(local_files_only=True, **kwargs)

    data_dir = os.path.join(root, "data")
    if not os.path.isdir(data_dir):
        print(f"No 'data' folder found in {repo}; reading .txt files from the repo root instead.")
        data_dir = root
    return data_dir, f"{repo}@{os.path.basename(root)[:7]}"