# -*- coding: utf-8 -*-
"""
Minimal HallDetect demo.

Scores a single (source, response) pair with the FED_score and prints the
claim -> evidence-span audit trail. This reproduces the worked example from the
paper's appendix ("A Long-Source Audit Trail").

Usage
-----
    # 1. Download the models once (see download_models.py), then:
    python demo.py
    python demo.py --model_path ./data/m_models/mistral_7b_q4km/Nous-Hermes-2-Mistral-7B-DPO.Q4_K_M.gguf
"""
import argparse

from halldetect import HallDetect
from src.modules.cfs_score import DEFAULT_LLM_PATH


# Paper appendix worked example.
SOURCE = (
    "The city council approved a new transit plan on Tuesday after months of debate. "
    "The plan allocates $4.2 million to extend the eastern light-rail line by three stations. "
    "Mayor Lena Ortiz said the expansion would cut average commute times in the eastern "
    "districts by roughly fifteen minutes. "
    "Construction is scheduled to begin in March 2026 and is expected to last two years. "
    "Council member David Hsu voted against the proposal, citing concerns about the municipal budget. "
    "The council also set aside $800,000 for accessibility upgrades at existing stations. "
    "Local business owners welcomed the decision, anticipating increased foot traffic. "
    "The plan does not include any changes to existing bus routes."
)
RESPONSE = (
    "The council approved a $4.2 million plan to extend the light-rail line. "
    "Mayor Ortiz opposed the expansion. "
    "The new stations will feature underground parking."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single HallDetect FED_score.")
    parser.add_argument("--model_path", default=DEFAULT_LLM_PATH,
                        help="Path to the GGUF claim-extractor model.")
    parser.add_argument("--n_gpu_layers", type=int, default=0,
                        help="GPU layers to offload for the extractor (0 = CPU).")
    parser.add_argument("--source", default=SOURCE, help="Source document D.")
    parser.add_argument("--response", default=RESPONSE, help="Generated response R.")
    args = parser.parse_args()

    scorer = HallDetect(model_path=args.model_path, n_gpu_layers=args.n_gpu_layers)
    result = scorer.score_pair(args.source, args.response)

    if result["error"]:
        print("Scoring failed:\n", result["error"])
        return

    verdict = "HALLUCINATED" if result["is_hallucinated"] else "FAITHFUL"
    print("\n" + "=" * 70)
    print(f"FED_score = {result['fed_score']:.3f}   ->   {verdict}")
    print("=" * 70)
    print("\nClaim-level audit trail:")
    for i, row in enumerate(result["audit_trail"], 1):
        print(f"\n  c{i}: {row['claim']}")
        print(f"      score          = {row['score']:+.2f}  ({row['verdict']})")
        print(f"      P(entailment)  = {row['p_entailment']:.1f}%")
        print(f"      P(contradiction)= {row['p_contradiction']:.1f}%")
        if row["entailment_span"]:
            print(f"      best E span    : {row['entailment_span']}")
        if row["contradiction_span"]:
            print(f"      best C span    : {row['contradiction_span']}")


if __name__ == "__main__":
    main()
