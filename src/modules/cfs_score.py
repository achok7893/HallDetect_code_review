# -*- coding: utf-8 -*-
"""
HallDetect core scorer: the FED_score (Factuality Entailment Decomposition score).

This module implements the four-phase HallDetect pipeline described in the paper
"Decomposed Entailment for Factuality Checking and Hallucination Detection":

    Phase I   - Atomic claim extraction        (generative, quantized LLM)
    Phase II  - Multi-scale contextual chunking (m in {1,2,4,8,16})
    Phase III - Contrastive NLI verification   (DeBERTa-v3 entailment engine)
    Phase IV  - Asymmetric aggregation          -> FED_score = 1 - G

Per atomic claim c_i:

    Score(c_i) = max_k P_NLI(Entailment | k, c_i)  -  max_k P_NLI(Contradiction | k, c_i)

with the best-entailing and best-contradicting chunks selected *independently*.
The response-level score gates on the sign of the per-claim scores:

    G = geometric_mean({Score(c_i)})   if all Score(c_i) > 0
    G = 0                              otherwise
    FED_score = 1 - G

A response is flagged as hallucinated when FED_score >= 0.5.

The class name ``HallucinationScorer`` and the output key ``halluc_score`` are kept
for backward compatibility with the experiment scripts; ``FEDScorer`` and the
``fed_score`` key are the paper-aligned names and are preferred in new code.
"""

import os
import re
import math
import time
import logging
import traceback
from math import ceil
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any

import torch
from datasets import Dataset
from llama_cpp import Llama
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import nltk
from nltk.tokenize import sent_tokenize


# --------------------------------------------------------------------------- #
# Environment setup (robust: never fail at import time)
# --------------------------------------------------------------------------- #
def _ensure_nltk() -> None:
    """Make sure an NLTK sentence tokenizer is available, quietly."""
    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            try:
                nltk.download(resource, quiet=True)
            except Exception:
                # punkt_tab only exists on newer NLTK; punkt is enough as a fallback.
                pass


_ensure_nltk()

# Ensure the log directory exists *before* configuring the file handler,
# otherwise importing this module raises FileNotFoundError.
os.makedirs("./logs", exist_ok=True)
_timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]
logging.basicConfig(
    filename=f"./logs/timing_{_timestamp}.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# Multi-scale chunking granularities (Phase II). |K| <= 31 for any document.
CHUNK_GRANULARITIES: Tuple[int, ...] = (1, 2, 4, 8, 16)

# Default local model paths (overridable via constructor arguments).
DEFAULT_LLM_PATH = "./data/m_models/mistral_7b_q4km/Nous-Hermes-2-Mistral-7B-DPO.Q4_K_M.gguf"
DEFAULT_NLI_MODEL = "./data/m_models/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
# Hugging Face fallback if the NLI model is not present locally.
NLI_MODEL_HF_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

# Decision threshold for the binary verdict (paper: fixed 0.5, no per-dataset tuning).
DEFAULT_THRESHOLD = 0.5


def timeit_logger(func):
    """Decorator to time a method and log its duration."""
    def wrapper(self, *args, **kwargs):
        start_time = time.time()
        logging.info(f"Started {func.__name__}")
        result = func(self, *args, **kwargs)
        duration = time.time() - start_time
        logging.info(f"Finished {func.__name__} in {duration:.4f} seconds")
        return result
    return wrapper


def safe_geometric_mean(numbers: List[float]) -> float:
    """
    Gated geometric mean (Phase IV aggregate ``G``).

    Returns 0 whenever the list is empty or *any* value is <= 0, so that a single
    net-contradicted claim (Score(c_i) <= 0) forces FED_score = 1. Otherwise the
    geometric mean is conjunctive (min-like): it is dominated by the weakest
    supported claim.
    """
    if not numbers or any(x <= 0 for x in numbers):
        return 0.0
    product = math.prod(numbers)
    return product ** (1.0 / len(numbers))


def clean_claims(text: str) -> List[str]:
    """Strip enumeration artifacts (leading digits, bullets, hyphens) and blanks."""
    lines = re.split(r"\n+", text.strip())
    return [
        re.sub(r"^[\d\-\u2022\)\. ]+", "", line).strip()
        for line in lines
        if line.strip()
    ]


def split_into_chunks(text: str, num_chunks: int) -> List[str]:
    """
    Split ``text`` into ``num_chunks`` contiguous groups of *whole sentences*
    (Phase II). Chunks are never cut mid-sentence; the last group may be smaller.
    """
    sentences = sent_tokenize(text)
    if not sentences:
        return []
    chunk_size = ceil(len(sentences) / num_chunks)
    return [
        " ".join(sentences[i:i + chunk_size])
        for i in range(0, len(sentences), chunk_size)
    ]


def build_context_library(text: str,
                          granularities: Tuple[int, ...] = CHUNK_GRANULARITIES) -> List[str]:
    """Build the multi-scale context library K by unioning chunks over all granularities."""
    chunks: List[str] = []
    for num_chunks in granularities:
        chunks.extend(split_into_chunks(text, num_chunks))
    return chunks


def find_best_chunk(entailment_fn,
                    chunks: List[str],
                    claim: str) -> Tuple[float, float, Optional[str], Optional[str]]:
    """
    Run NLI for a claim against every chunk and return, selected *independently*:
        (best entailment prob, best contradiction prob,
         best-entailing chunk,  best-contradicting chunk)
    Probabilities are on the [0, 1] scale.
    """
    best_pos_score, best_neg_score = 0.0, 0.0
    best_chunk_pos, best_chunk_neg = None, None
    for chunk in chunks:
        try:
            scores = entailment_fn(chunk, claim)
            pos_score = scores["entailment"] / 100.0
            neg_score = scores["contradiction"] / 100.0
            if pos_score > best_pos_score:
                best_pos_score, best_chunk_pos = pos_score, chunk
            if neg_score > best_neg_score:
                best_neg_score, best_chunk_neg = neg_score, chunk
        except Exception:
            logging.error("An error occurred while scoring a chunk.")
            logging.info(f"THE CHUNK IS {chunk}")
            logging.info(f"THE CLAIM IS {claim}")
            logging.error(traceback.format_exc())
            continue
    return best_pos_score, best_neg_score, best_chunk_pos, best_chunk_neg


class HallucinationScorer:
    """
    HallDetect / FED_score scorer.

    Parameters
    ----------
    model_path : str
        Path to a GGUF quantized generative LLM used for claim extraction (Phase I).
    nli_model_name : str
        Path or Hugging Face id of the DeBERTa-v3 NLI model (Phase III). If the
        local path is missing, the public Hugging Face checkpoint is used.
    n_ctx, n_threads : int
        llama.cpp runtime settings for the extractor.
    n_gpu_layers : int
        Number of transformer layers to offload to the GPU for the extractor.
        0 = CPU only (safe default that runs everywhere); set to a positive value
        (or -1 to offload all) when a CUDA-enabled llama.cpp build is available.
    threshold : float
        Decision threshold for the binary verdict (default 0.5).
    """

    def __init__(self,
                 model_path: str = DEFAULT_LLM_PATH,
                 nli_model_name: str = DEFAULT_NLI_MODEL,
                 n_ctx: int = 2048,
                 n_threads: int = 4,
                 n_gpu_layers: int = 0,
                 threshold: float = DEFAULT_THRESHOLD,
                 verbose: bool = False):
        self.threshold = threshold

        # Fall back to the public checkpoint if the local NLI model is absent.
        if not os.path.exists(nli_model_name):
            logging.info(
                f"Local NLI model '{nli_model_name}' not found; "
                f"falling back to Hugging Face id '{NLI_MODEL_HF_ID}'."
            )
            nli_model_name = NLI_MODEL_HF_ID
        self.nli_model_name = nli_model_name

        print("Loading quantized generative model (claim extractor)...")
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading NLI entailment model: {self.nli_model_name}")
        self.nli_tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
        self.nli_model = (
            AutoModelForSequenceClassification
            .from_pretrained(self.nli_model_name)
            .to(self.device)
        )
        self.nli_model.eval()

        # Resolve NLI class order from the model config instead of hardcoding it,
        # so entailment/neutral/contradiction are always read from the right logits.
        self.label_index = {
            label.lower(): idx
            for idx, label in self.nli_model.config.id2label.items()
        }
        for required in ("entailment", "neutral", "contradiction"):
            assert required in self.label_index, (
                f"NLI model '{self.nli_model_name}' is missing the '{required}' "
                f"label; got {self.nli_model.config.id2label}."
            )

    # ---------------------- Phase I: claim extraction ---------------------- #
    @timeit_logger
    def _extract_claims(self, answer: str) -> List[str]:
        """
        Decompose ``answer`` (the response R) into atomic claims with a copy-faithful
        prompt. The claim cap is min(10, 4 * n_sentences).
        """
        sentence_count = len(sent_tokenize(answer))
        max_claims = min(10, 4 * sentence_count)
        prompt = f"""Extract the factual claims from the following answer.
        Each claim must be taken exactly as it is written in the answer,
        even if it appears implausible, incorrect, or contradictory.
        Do not use outside knowledge. Do not fix, rephrase, or interpret claims.
        Your task is to copy the claims into standalone sentences exactly as stated.
        List up to {max_claims} claims. No explanations, no corrections.

        Answer:
        \"\"\"{answer}\"\"\"

        Claims:
        """
        with torch.no_grad():
            output = self.llm(prompt=prompt, stop=["\n\n"], temperature=0.2, max_tokens=512)
        text = output["choices"][0]["text"]
        del output
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return clean_claims(text)

    # ---------------------- Phase III: NLI verification -------------------- #
    def _all_entailment_scores(self, premise: str, hypothesis: str) -> Dict[str, float]:
        """
        Three-way NLI softmax for (premise, hypothesis), returned as percentages
        keyed by 'entailment', 'neutral', 'contradiction'.
        """
        with torch.no_grad():
            inputs = self.nli_tokenizer(
                premise, hypothesis, truncation=True, return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            logits = self.nli_model(**inputs)["logits"][0]
            probs = torch.softmax(logits, dim=-1).tolist()
        del inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            name: round(float(probs[idx]) * 100, 1)
            for name, idx in self.label_index.items()
        }

    @timeit_logger
    def _entailment_score(self, premise: str, hypothesis: str) -> float:
        """Entailment probability (percentage) for (premise, hypothesis)."""
        return self._all_entailment_scores(premise, hypothesis)["entailment"]

    # ---------------------- Phases II-IV: full pipeline -------------------- #
    @timeit_logger
    def score(self, example: Dict[str, str]) -> Dict[str, Any]:
        """
        Compute the FED_score for one (source, response) pair.

        Parameters
        ----------
        example : dict with keys 'source' and 'response'.

        Returns
        -------
        dict with:
            fed_score / halluc_score : float in [0, 1] (>= threshold => hallucinated)
            is_hallucinated          : bool
            claims                   : list[str]           (Phase I output)
            score_per_claim          : list[float]         (Score(c_i) in [-1, 1])
            best_chunk               : list[(E_chunk, C_chunk)]
            audit_trail              : list[dict]          (claim -> span mapping)
            error                    : str or None
        """
        source_doc = example["source"]
        generated_answer = example["response"]

        empty_result = {
            "fed_score": 0.0, "halluc_score": 0.0, "is_hallucinated": False,
            "claims": [], "score_per_claim": [], "best_chunk": [],
            "audit_trail": [], "error": None,
        }

        try:
            claims = self._extract_claims(generated_answer)
            if not claims:
                return empty_result

            logging.info("########## NEW SCORE GENERATION #############")
            logging.info(f"THE SOURCE DOC: {source_doc}")
            logging.info(f"THE GENERATED ANSWER: {generated_answer}")

            # Phase II: build the multi-scale context library once per document.
            chunks = build_context_library(source_doc)

            score_per_claim: List[float] = []
            best_chunks: List[Tuple[Optional[str], Optional[str]]] = []
            audit_trail: List[Dict[str, Any]] = []

            # Phase III: contrastive verification, claim by claim.
            for claim in claims:
                p_e, p_c, chunk_e, chunk_c = find_best_chunk(
                    self._all_entailment_scores, chunks, claim
                )
                claim_score = p_e - p_c
                score_per_claim.append(claim_score)
                best_chunks.append((chunk_e, chunk_c))
                audit_trail.append({
                    "claim": claim,
                    "score": claim_score,
                    "p_entailment": p_e,
                    "p_contradiction": p_c,
                    "entailment_span": chunk_e,
                    "contradiction_span": chunk_c,
                    "verdict": (
                        "contradicted" if claim_score < 0
                        else "unsupported" if claim_score == 0
                        else "supported"
                    ),
                })

            # Phase IV: asymmetric aggregation.
            fed_score = 1.0 - safe_geometric_mean(score_per_claim)

            return {
                "fed_score": fed_score,
                "halluc_score": fed_score,  # backward-compatible alias
                "is_hallucinated": fed_score >= self.threshold,
                "claims": claims,
                "score_per_claim": score_per_claim,
                "best_chunk": best_chunks,
                "audit_trail": audit_trail,
                "error": None,
            }

        except Exception:
            full_error_message = traceback.format_exc()
            logging.error(full_error_message)
            return {
                "fed_score": None, "halluc_score": None, "is_hallucinated": None,
                "claims": [], "score_per_claim": [], "best_chunk": [],
                "audit_trail": [], "error": full_error_message,
            }

    def score_pair(self, source: str, response: str) -> Dict[str, Any]:
        """Convenience wrapper: score a (source, response) pair given as two strings."""
        return self.score({"source": source, "response": response})

    @timeit_logger
    def batch_score(self, docs: List[str], answers: List[str]) -> List[Dict[str, Any]]:
        """Score parallel lists of documents and responses."""
        ds = Dataset.from_dict({"source": docs, "response": answers})
        start_time = time.time()
        ds = ds.map(lambda x: {"result": self.score(x)}, batched=False)
        print(f"Batch processed in {time.time() - start_time:.2f} seconds")
        return ds["result"]


# Paper-aligned aliases (preferred in new code).
FEDScorer = HallucinationScorer
HallDetect = HallucinationScorer


# --------------------------------------------------------------------------- #
# Minimal self-test (requires the models to be present locally).
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    scorer = HallucinationScorer()

    test_cases = [
        {"source": "Marie Curie was born in Poland and discovered polonium.",
         "response": "She was born in Germany."},
        {"source": "The Eiffel Tower is in Paris.",
         "response": "The Eiffel Tower is in Paris."},
        {"source": "Einstein developed the theory of relativity.",
         "response": "Einstein invented the lightbulb."},
    ]

    for i, case in enumerate(test_cases, 1):
        result = scorer.score(case)
        print(f"\n--- Test Case {i} ---")
        print(f"Source:   {case['source']}")
        print(f"Response: {case['response']}")
        print(f"FED_score: {result['fed_score']:.2f} "
              f"({'HALLUCINATED' if result['is_hallucinated'] else 'faithful'})")
