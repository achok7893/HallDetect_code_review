# -*- coding: utf-8 -*-
"""
HallDetect command-line interface.

Score how faithful a generated RESPONSE is to a SOURCE document using the
FED_score. Inputs can be given inline or read from files, and output can be
human-readable or JSON.

Examples
--------
    python cli.py --source "Paris is in France." --response "Paris is in Germany."
    python cli.py --source-file article.txt --response-file summary.txt --json
    python cli.py --source-file d.txt --response-file r.txt \\
        --model-path ./data/m_models/mistral_7b_q4km/Nous-Hermes-2-Mistral-7B-DPO.Q4_K_M.gguf
"""
import sys
import json
import argparse

from halldetect import HallDetect
from src.modules.cfs_score import DEFAULT_LLM_PATH, DEFAULT_NLI_MODEL, DEFAULT_THRESHOLD


def _read(inline, path, label):
    if inline is not None:
        return inline
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    sys.exit(f"error: provide --{label} or --{label}-file")


def main() -> None:
    p = argparse.ArgumentParser(
        description="HallDetect FED_score for one (source, response) pair.")
    p.add_argument("--source")
    p.add_argument("--source-file")
    p.add_argument("--response")
    p.add_argument("--response-file")
    p.add_argument("--model-path", default=DEFAULT_LLM_PATH,
                   help="GGUF claim-extractor path.")
    p.add_argument("--nli-model", default=DEFAULT_NLI_MODEL,
                   help="DeBERTa-v3 NLI model path or HF id.")
    p.add_argument("--n-gpu-layers", type=int, default=0,
                   help="GPU layers to offload for the extractor (0 = CPU).")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--json", action="store_true", help="Emit raw JSON.")
    args = p.parse_args()

    source = _read(args.source, args.source_file, "source")
    response = _read(args.response, args.response_file, "response")

    scorer = HallDetect(model_path=args.model_path, nli_model_name=args.nli_model,
                        n_gpu_layers=args.n_gpu_layers, threshold=args.threshold)
    result = scorer.score_pair(source, response)

    if args.json:
        # Drop chunk duplicates already captured in audit_trail for compactness.
        result.pop("best_chunk", None)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    if result["error"]:
        sys.exit("Scoring failed:\n" + result["error"])

    verdict = "HALLUCINATED" if result["is_hallucinated"] else "FAITHFUL"
    print(f"FED_score = {result['fed_score']:.3f}  ->  {verdict}")
    for i, row in enumerate(result["audit_trail"], 1):
        print(f"  c{i} [{row['verdict']:>12}] {row['score']:+.2f}  {row['claim']}")


if __name__ == "__main__":
    main()
