# -*- coding: utf-8 -*-

import re
import time
import logging
from typing import List
from llama_cpp import Llama
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from datasets import Dataset
from datetime import datetime 
import traceback
import torch
import torch.nn.functional as F
import nltk
nltk.download('punkt')
from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import math
from math import ceil
from typing import List, Tuple, Optional


# Setup logger
timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]  # Drop the last 3 digits to get milliseconds instead of microseconds

logging.basicConfig(filename=f"./logs/timing_{timestamp}.log", level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")

def timeit_logger(func):
    """Decorator to time a function and log its duration."""
    def wrapper(self, *args, **kwargs):
        start_time = time.time()
        logging.info(f"Started {func.__name__}")
        result = func(self, *args, **kwargs)
        end_time = time.time()
        duration = end_time - start_time
        logging.info(f"Finished {func.__name__} in {duration:.4f} seconds")
        return result
    return wrapper

def safe_geometric_mean(numbers):
    if not numbers or any(x <= 0 for x in numbers):
        return 0
    product = math.prod(numbers)
    return product ** (1 / len(numbers))

def clean_claims(text):
    lines = re.split(r'\n+', text.strip())
    return [
        re.sub(r'^[\d\-\•\)\. ]+', '', line).strip()
        for line in lines if line.strip()
    ]



def split_into_chunks(text: str, num_chunks: int) -> List[str]:
    sentences = nltk.sent_tokenize(text)
    chunk_size = ceil(len(sentences) / num_chunks)
    return [
        " ".join(sentences[i:i + chunk_size])
        for i in range(0, len(sentences), chunk_size)
    ]

def find_best_chunk(entailment_fn, chunks: List[str], claim: str) -> Optional[Tuple[float, str]]:
    """
    Try entailment for all chunks and return the best (score, chunk) tuple.
    """
    best_pos_score = 0
    best_neg_score = 0
    best_chunk_pos = None
    best_chunk_neg = None
    for chunk in chunks:

        try:
            scores = entailment_fn(chunk, claim)
            score_entailment = scores["entailment"]/ 100
            score_contradiction = scores["contradiction"]/ 100
            pos_score = score_entailment
            neg_score = score_contradiction
            if pos_score > best_pos_score:
                best_pos_score = pos_score
                best_chunk_pos = chunk

            if neg_score > best_neg_score:
                best_neg_score = neg_score
                best_chunk_neg = chunk

        except Exception as e:
            full_error_message = traceback.format_exc()
            logging.error("AN ERROR OCCURED WITH THE FOLLOWING CHUNK")
            logging.info(f"THE CHUNK IS {chunk}")
            logging.info(f"THE CLAIM IS {claim}")
            logging.error(full_error_message)
            continue
    return best_pos_score, best_neg_score, best_chunk_pos, best_chunk_neg



class HallucinationScorer:
    def __init__(self, model_path: str = "./data/m_models/mistral_7b_q4km/Nous-Hermes-2-Mistral-7B-DPO.Q4_K_M.gguf", nli_model_name: str = "./data/m_models/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"): #MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
        """
        Initialize the hallucination scorer with a local quantized LLM and a transformer NLI model.
        """
        print("Loading quantized LLaMA model...")
        self.nli_model_name = nli_model_name
        self.llm = Llama(
            model_path=model_path,
            n_ctx=2048,
            n_threads=4,
            verbose=True
        )
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

        print(f"Loading entailment model: {self.nli_model_name}")
        tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.nli_model_name).to(self.device)
        self.nli_tokenizer = tokenizer
        self.nli_model = model

    @timeit_logger
    def _extract_claims(self, answer: str) -> List[str]:
        """
        Use quantized LLM to extract standalone factual claims from the answer.
        Each claim must be short and stated exactly as written in the input.
        No commentary, explanation, or corrections should be included.
        """
    #     prompt = f"""You are a helpful assistant. Your task is to extract only the factual and the important claims made in the following answer. 
    # Each claim should be presented as a standalone sentence. The maximum number of claims to be extracted is 4.
    # ⚠️ Do not add any comments, corrections, notes, or explanations.
    # ⚠️ Only include what is explicitly stated in the answer. 
    # ⚠️ Do not rephrase or fix incorrect claims.

    # Answer:
    # \"\"\"{answer}\"\"\"

    # Extracted factual claims (one per line):"""
    #     # Cleaner, sharper prompt
    #     prompt = f"""Extract the factual claims from the following answer. Each claim must be explicitly stated and stand alone as a sentence. Do not rephrase or correct any claims. List up to 4 claims. No explanations.

    #     Answer:
    #     \"\"\"{answer}\"\"\"

    #     Claims:
    #     """
        
        
    #     # Count the number of sentences in the answer
    #     sentence_count = len(sent_tokenize(answer))
    #     max_claims = min(10, 4 * sentence_count)  # max 4, but no more than twice the sentence count

    #     # Build the prompt dynamically
    #     prompt = f"""Extract the factual claims from the following answer. Each claim must be explicitly stated and stand alone as a sentence. Do not rephrase or correct any claims. List up to {max_claims} claims. No explanations.

    #     Answer:
    #     \"\"\"{answer}\"\"\"

    #     Claims:
    #     """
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
        torch.cuda.empty_cache()
        return clean_claims(text)


    @timeit_logger
    def _generate_contrastive_claim(self, claim: str) -> str:
        """
        Generate a minimally modified, false version of a factual claim.
        The output should preserve the structure and change only one key detail.
        Avoid rephrasing or elaboration.
        """

        prompt = f"""You are a helpful assistant. Your task is to make a factual claim slightly incorrect by changing only one word or adding a negation, while keeping the structure and wording of the original.

    Here are some examples:

    Original factual claim: "Barack Obama was born in Hawaii."
    Incorrect version: "Barack Obama was born in Kenya."

    Original factual claim: "The Great Wall of China is located in Asia."
    Incorrect version: "The Great Wall of China is located in Europe."

    Original factual claim: "Marie Curie discovered polonium."
    Incorrect version: "Marie Curie did not discover polonium."

    Now do the same:

    Original factual claim: "{claim}"
    Incorrect version:"""
        
        with torch.no_grad():
            output = self.llm(prompt=prompt, stop=["\n"], temperature=0.3, max_tokens=64)
        result = output["choices"][0]["text"].strip().strip('"')

        # Optionally: avoid exact repetition
        if result.lower() == claim.lower():
            result = claim.replace("is", "is not") if " is " in claim else "Not " + claim
        del output
        torch.cuda.empty_cache()
        return result


    #@timeit_logger
    def _all_entailment_scores(self, premise:str, hypothesis:str) -> dict:

        with torch.no_grad():
            inputs = self.nli_tokenizer(premise, hypothesis, truncation=True, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            output = self.nli_model(**inputs)
            prediction = torch.softmax(output["logits"][0], -1).tolist()

            # Free GPU memory after use
        del inputs, output
        torch.cuda.empty_cache()

        label_names = ["entailment", "neutral", "contradiction"]
        prediction = {name: round(float(pred) * 100, 1) for pred, name in zip(prediction, label_names)}
        return prediction


    @timeit_logger
    def _entailment_score(self, premise: str, hypothesis: str) -> float:
        """
        Compute the entailment score between a premise and a hypothesis using an NLI model.

        Note:
        The NLI model used returns scores with labels as 'LABEL_0', 'LABEL_1', and 'LABEL_2' instead of
        textual labels. By convention for this model:
            - LABEL_0 = Contradiction
            - LABEL_1 = Neutral
            - LABEL_2 = Entailment

        We extract the score corresponding to LABEL_2 as the entailment score.

        Args:
            premise (str): The premise text (e.g., source document).
            hypothesis (str): The hypothesis text (e.g., claim or statement to verify).

        Returns:
            float: The entailment score ∈ [0,1], higher means stronger entailment.
        """

        logging.info("PREDICTION ENTAILEMENT")

        prediction = self._all_entailment_scores(premise=premise, hypothesis=hypothesis)

        return prediction["entailment"]


    @timeit_logger
    def score(self, example: dict) -> dict:
        """
        Compute hallucination score between source and answer.
        Returns a dict with hallucination score and supporting details.
        """
        source_doc = example["source"]
        generated_answer = example["response"]

        try:
            claims = self._extract_claims(generated_answer)
            if not claims:
                return {
                    "halluc_score": 0.0,
                    "claims": [],
                    "contrastive_claims": [],
                    "detailed_claim_entailement_scores": [],
                    "detailed_contrastive_claim_entailement_scores": [],
                    "error": None
                }

            logging.info("########## NEW SCORE GENERATION #############")
            logging.info(f"THE SOURCE DOC: {source_doc}")
            logging.info(f"THE GENERATED ANSWER: {generated_answer}")


            #contrastive_claims = [self._generate_contrastive_claim(c) for c in claims]

            score_per_claim = []
            l_best_chunks = []

            for claim in claims:

                chunks = []
                
                for n_chunks in [1, 2, 4, 8, 16]:
                    chunks = chunks + split_into_chunks(source_doc, n_chunks)

                best_pos_score, best_neg_score, best_chunk_pos, best_chunk_neg = find_best_chunk(self._all_entailment_scores, chunks, claim)
                final_score = best_pos_score - best_neg_score
                
                score_per_claim.append(final_score) # EXP 9 score_claim - score_contrastive
                l_best_chunks.append((best_chunk_pos, best_chunk_neg))

            final_score = 1 - safe_geometric_mean(score_per_claim)

            return {
                "halluc_score": final_score,
                "claims": claims,
                "best_chunk": l_best_chunks,
                "score_per_claim": score_per_claim,
                "error": None
            }

        except Exception as e:
            full_error_message = traceback.format_exc()
            logging.error(full_error_message)
            return {
                "halluc_score": None,
                "claims": [],
                "contrastive_claims": [],
                "best_chunk": [],
                "score_per_claim": [],
                "error": full_error_message
            }
    
    @timeit_logger
    def batch_score(self, docs, answers):
        data = {"source": docs, "response": answers}
        ds = Dataset.from_dict(data)
        start_time = time.time()
        ds = ds.map(lambda x: {"halluc_score": self.score(x)}, batched=False)
        elapsed = time.time() - start_time
        print(f"Batch processed in {elapsed:.2f} seconds")
        return ds["halluc_score"]


# -------------------------------
# Test the class if run directly
# -------------------------------
if __name__ == "__main__":
    # Replace with the path to your local LLaMA 3 GGUF file
    MODEL_PATH = "llama-3-8b-instruct.Q4_K_M.gguf"

    scorer = HallucinationScorer(MODEL_PATH)

    test_cases = [
        {
            "source": "Marie Curie was born in Poland and discovered polonium.",
            "response": "She was born in Germany."
        },
        {
            "source": "The Eiffel Tower is in Paris.",
            "response": "The Eiffel Tower is in Paris."
        },
        {
            "source": "Einstein developed the theory of relativity.",
            "response": "Einstein invented the lightbulb."
        }
    ]

    for i, case in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i} ---")
        print(f"Source: {case['source']}")
        print(f"Response: {case['response']}")
        score = scorer.score(case["source"], case["response"])
        print(f"Hallucination Score: {score:.2f}")
