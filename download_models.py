# -*- coding: utf-8 -*-
"""
Download every model HallDetect needs into ./data/m_models/.

Components (all runnable on a single consumer GPU):
  * Claim extractors (Phase I), 4-bit GGUF:
      - Mistral  : Nous-Hermes-2-Mistral-7B-DPO  (Q4_K_M)
      - Llama    : Meta-Llama-3.1-8B-Instruct     (Q4_K_M)
      - Gemma    : gemma-2-9b-it                   (Q4_K_M)
  * NLI verifier (Phase III):
      - DeBERTa-v3-large-mnli-fever-anli-ling-wanli (~435M)
  * Embedding model (baselines: QwenScore / SelfCheck):
      - Qwen embedding model

Usage
-----
    python download_models.py                 # everything
    python download_models.py --only mistral nli
    python download_models.py --list
"""
import os
import argparse

from huggingface_hub import hf_hub_download, snapshot_download

MODELS_DIR = "./data/m_models"

# name -> (kind, repo_id, filename_or_None, local_subdir)
GGUF = {
    "mistral": ("bartowski/Nous-Hermes-2-Mistral-7B-DPO-GGUF",
                "Nous-Hermes-2-Mistral-7B-DPO.Q4_K_M.gguf", "mistral_7b_q4km"),
    "llama":   ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
                "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", "llama_3_1_8b"),
    "gemma":   ("bartowski/gemma-2-9b-it-GGUF",
                "gemma-2-9b-it-Q4_K_M.gguf", "gemma_2_9b"),
}
REPOS = {
    "nli":   ("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
              "DeBERTa-v3-large-mnli-fever-anli-ling-wanli"),
    "embed": ("Qwen/Qwen2.5-0.5B",  # embedding backbone used by the baselines
              "Qwen2.5-0.5B-Embed"),
}
ALL = list(GGUF) + list(REPOS)


def _download_gguf(name: str) -> None:
    repo_id, filename, subdir = GGUF[name]
    local_dir = os.path.join(MODELS_DIR, subdir)
    os.makedirs(local_dir, exist_ok=True)
    print(f"[{name}] {filename} -> {local_dir}")
    hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir)


def _download_repo(name: str) -> None:
    repo_id, subdir = REPOS[name]
    local_dir = os.path.join(MODELS_DIR, subdir)
    os.makedirs(local_dir, exist_ok=True)
    print(f"[{name}] snapshot {repo_id} -> {local_dir}")
    snapshot_download(repo_id=repo_id, local_dir=local_dir)


def download(name: str) -> None:
    if name in GGUF:
        _download_gguf(name)
    elif name in REPOS:
        _download_repo(name)
    else:
        raise ValueError(f"unknown model '{name}'; choose from {ALL}")


def main() -> None:
    p = argparse.ArgumentParser(description="Download HallDetect models.")
    p.add_argument("--only", nargs="+", metavar="NAME",
                   help=f"Subset to fetch. Choices: {ALL}")
    p.add_argument("--list", action="store_true", help="List models and exit.")
    args = p.parse_args()

    if args.list:
        print("Available models:", ", ".join(ALL))
        return

    targets = args.only or ALL
    for name in targets:
        download(name)
    print("\nDone. Models are under", MODELS_DIR)


if __name__ == "__main__":
    main()
