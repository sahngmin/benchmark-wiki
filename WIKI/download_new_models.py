"""
Download GritLM-7B and Promptriever (adapter + base model) to the local models/ directory.

Usage:
    python download_new_models.py

Prerequisites:
    pip install gritlm peft huggingface_hub
    huggingface-cli login   # Required for gated model: meta-llama/Meta-Llama-3.1-8B-Instruct
"""

import os
from huggingface_hub import snapshot_download

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(BASE_DIR, "models")

DOWNLOADS = [
    {
        "repo_id": "GritLM/GritLM-7B",
        "local_name": "GritLM-7B",
        "description": "GritLM-7B (Embedding model, ~14GB in bf16)",
    },
    {
        "repo_id": "samaya-ai/promptriever-llama3.1-8b-instruct-v1",
        "local_name": "promptriever-llama3.1-8b-instruct-v1",
        "description": "Promptriever PEFT adapter (small, ~200MB)",
    },
    {
        "repo_id": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "local_name": "Meta-Llama-3.1-8B-Instruct",
        "description": "Llama-3.1-8B-Instruct base model for Promptriever (~16GB, gated - requires HF login)",
    },
]


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    for item in DOWNLOADS:
        local_dir = os.path.join(MODELS_DIR, item["local_name"])

        if os.path.exists(local_dir) and os.listdir(local_dir):
            print(f"[Skip] {item['description']}")
            print(f"        Already exists at: {local_dir}\n")
            continue

        print(f"[Downloading] {item['description']}")
        print(f"  From:  {item['repo_id']}")
        print(f"  To:    {local_dir}")

        try:
            snapshot_download(
                repo_id=item["repo_id"],
                local_dir=local_dir,
                local_dir_use_symlinks=False,
            )
            print(f"  [Done]\n")
        except Exception as e:
            print(f"  [Error] {e}")
            print(f"  Hint: For gated models, run 'huggingface-cli login' first.\n")

    print("=== Download complete ===")
    print(f"Models directory: {MODELS_DIR}")
    print("Contents:")
    for name in sorted(os.listdir(MODELS_DIR)):
        full = os.path.join(MODELS_DIR, name)
        if os.path.isdir(full):
            print(f"  {name}/")


if __name__ == "__main__":
    main()
