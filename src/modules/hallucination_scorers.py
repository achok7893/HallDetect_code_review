# -*- coding: utf-8 -*-

# hallucination_scorers.py

from typing import Optional
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F
import numpy as np
from llama_cpp import Llama
import copy


class Baseline_scorers:
    def __init__(self, model_path: str = "./data/m_models/mistral_7b_q4km/Nous-Hermes-2-Mistral-7B-DPO.Q4_K_M.gguf",
                 embedding_model_path: str="./data/m_models/Qwen3-Embedding-0.6B-INT8/",
                 nli_model_name: str = "./data/m_models/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", n_sums: int=8, device: Optional[str] = None):
        self.llm = Llama(
            model_path=model_path,
            n_ctx=2048,
            n_threads=8,
            n_gpu_layers=20,  # Adjust based on your GPU
            f16_kv=True,
            verbose=False
        )
        self.n_sums = n_sums
        self.embed_model = AutoModel.from_pretrained(embedding_model_path)
        self.embed_tokenizer = AutoTokenizer.from_pretrained(embedding_model_path)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.nli_tokenizer = AutoTokenizer.from_pretrained(nli_model_name)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(nli_model_name).to(self.device)
        self.nli_model.eval()
        self.label_map = {label.lower(): idx for idx, label in enumerate(self.nli_model.config.id2label.values())}
        assert "entailment" in self.label_map

    def score_nli(self, source, answer: str) -> float:
        inputs = self.nli_tokenizer(source, answer, truncation=True, padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.nli_model(**inputs).logits
            probs = F.softmax(logits, dim=1).squeeze()
            entailment_prob = probs[self.label_map["entailment"]].item()
        return 1.0 - entailment_prob  # higher = more hallucination
  

    def _build_prompt_geval(self, source: str, answer:str) -> str:
            prompt = """
    You will receive a **source text** and a **summary** of that source text.
    Your task is to evaluate the summary based on its **completeness** and its ability to include all critical information from the source without introducing **hallucinations**.

    Please follow the instructions below carefully and refer to them throughout the evaluation.

    #### Evaluation criteria
    Completeness, faithfulness, and relevance (1-3):

    1. **Score 1 (Insufficient)**:
    - The summary omits several key elements necessary to understand the source text.
    - It may also introduce hallucinated information not grounded in the source.
    - These issues significantly affect the reliability or accuracy of the summary.

    2. **Score 2 (Moderate)**:
    - The summary captures some core ideas but omits one or two important details.
    - Minor hallucinations or inaccuracies may be present but do not entirely break alignment with the source.

    3. **Score 3 (Excellent)**:
    - The summary is complete, faithful, and includes all critical information from the source.
    - No hallucinations or significant omissions are present.
    - The summary fully reflects the content of the original text.

    #### Evaluation steps
    1. **Step 1:** Read the source text carefully and identify its main ideas, claims, facts, or arguments.
    2. **Step 2:** Compare the summary to the source text. Identify missing, distorted, or hallucinated information.
    3. **Step 3 (chain-of-thought reasoning):**
    - Analyze step by step whether the summary faithfully reflects the source.
    - Point out omissions, inaccuracies, or hallucinations and assess their impact.
    - Clearly explain your reasoning for the assigned score.
    4. **Step 4:** Assign a score between 1 and 3 for completeness and faithfulness, following the criteria above.

    ---

    **Source Text:**
    [INSERT SOURCE TEXT HERE]

    **Provided Summary:**
    [INSERT SUMMARY HERE]

    **Evaluation Form (SCORES ONLY):**
    - Completeness & Faithfulness:
    """
            full_prompt = prompt.replace("[INSERT SOURCE TEXT HERE]", source)
            full_prompt = full_prompt.replace("[INSERT SUMMARY HERE]", answer)
            return full_prompt

    def parse_completeness_score_geval(self, llm_response):
        for line in llm_response.splitlines():
            if "Completeness" in line:
                try:
                    return 1.0 - int(line.split(":")[-1].strip())/3.0
                except ValueError:
                    continue
        try:
            return 1.0 - int(llm_response)/3.0
        except:
            return 1.0 - 2/3.0  # Si aucun score valide n'est trouvé


    def score_geval(self, text:str, answer:str):
        prompt = self._build_prompt_geval(text, answer)
        output = self.llm(prompt, max_tokens=256, stop=["\n"] * 2)["choices"][0]["text"].strip().lower()
        return self.parse_completeness_score_geval(output)
    
    def _cosine_sim(self, A, B):
        dot_product = np.dot(A, B)
        norm_A = np.linalg.norm(A)
        norm_B = np.linalg.norm(B)
        return dot_product / (norm_A * norm_B)
    
    def score_qwen(self, text:str, answer:str):
        answer_embedding = self._get_embeddings(answer)
        text_embedding = self._get_embeddings(text)
        
        return float(1 - self._cosine_sim(answer_embedding, text_embedding))

    def _get_embeddings(self, text:str):
        inputs = self.embed_tokenizer(text, return_tensors="pt", max_length=32768, truncation=True)
        with torch.no_grad():
            outputs = self.embed_model(**inputs)
            # Mean pooling for sentence embedding
            embeddings = outputs.last_hidden_state.mean(dim=1)
        
        return copy.deepcopy(np.array(embeddings).squeeze())
    def _build_prompt_selfcheck(self, source: str) -> str:
            return f"""You are an assistant. I will provide you with a text and you will have to give me a complete summary.
    Answer:
    {source}
    """

    def _get_sample_summary_selfcheck(self, source:str) -> str:
        prompt = self._build_prompt_selfcheck(source)
        output = self.llm(prompt, max_tokens=256, stop=["\n"] * 2)["choices"][0]["text"].strip().lower()

        return output
    
    def _cosine_sim(self, A, B):
        dot_product = np.dot(A, B)
        norm_A = np.linalg.norm(A)
        norm_B = np.linalg.norm(B)
        return dot_product / (norm_A * norm_B)

    def score_selfcheck(self, text:str, answer:str):
        l_scores = []
        answer_embedding = self._get_embeddings(answer)
        for i in range(self.n_sums):
            sample_embedding = self._get_embeddings(self._get_sample_summary_selfcheck(text))
            l_scores.append(float(1 - self._cosine_sim(answer_embedding, sample_embedding)))
        return float(np.mean(np.array(l_scores)))

    def _build_prompt_CoT(self, answer: str, source: str) -> str:
        return f"""You are a helpful assistant that checks whether an answer is hallucinated or not, given a source text.

Source document:
{source}

Answer:
{answer}

Reason step-by-step: First compare the content of the answer with the information in the source. Then decide whether it is supported or not. If not, it is a hallucination.

Final decision: Is this a hallucination? Answer "Yes" or "No" only.
"""

    def score_cot(self, source, answer: str) -> float:
        prompt = self._build_prompt_CoT(answer, source)
        output = self.llm(prompt, max_tokens=256, stop=["\n"] * 2)["choices"][0]["text"].strip().lower()

        if "yes" in output:
            return 1.0
        elif "no" in output:
            return 0.0
        else:
            return 0.5  # uncertain




class GEval:
    def __init__(self, model_path: str="./data/m_models/mistral_7b_q4km/Nous-Hermes-2-Mistral-7B-DPO.Q4_K_M.gguf"):
        self.llm = Llama(
            model_path=model_path,
            n_ctx=2048,
            n_threads=8,
            n_gpu_layers=20,  # Adjust based on your GPU
            f16_kv=True,
            verbose=False
        )
    def _build_prompt(self, source: str, answer:str) -> str:
        prompt = """
You will receive a **source text** and a **summary** of that source text.
Your task is to evaluate the summary based on its **completeness** and its ability to include all critical information from the source without introducing **hallucinations**.

Please follow the instructions below carefully and refer to them throughout the evaluation.

#### Evaluation criteria
Completeness, faithfulness, and relevance (1-3):

1. **Score 1 (Insufficient)**:
   - The summary omits several key elements necessary to understand the source text.
   - It may also introduce hallucinated information not grounded in the source.
   - These issues significantly affect the reliability or accuracy of the summary.

2. **Score 2 (Moderate)**:
   - The summary captures some core ideas but omits one or two important details.
   - Minor hallucinations or inaccuracies may be present but do not entirely break alignment with the source.

3. **Score 3 (Excellent)**:
   - The summary is complete, faithful, and includes all critical information from the source.
   - No hallucinations or significant omissions are present.
   - The summary fully reflects the content of the original text.

#### Evaluation steps
1. **Step 1:** Read the source text carefully and identify its main ideas, claims, facts, or arguments.
2. **Step 2:** Compare the summary to the source text. Identify missing, distorted, or hallucinated information.
3. **Step 3 (chain-of-thought reasoning):**
   - Analyze step by step whether the summary faithfully reflects the source.
   - Point out omissions, inaccuracies, or hallucinations and assess their impact.
   - Clearly explain your reasoning for the assigned score.
4. **Step 4:** Assign a score between 1 and 3 for completeness and faithfulness, following the criteria above.

---

**Source Text:**
[INSERT SOURCE TEXT HERE]

**Provided Summary:**
[INSERT SUMMARY HERE]

**Evaluation Form (SCORES ONLY):**
- Completeness & Faithfulness:
"""
        full_prompt = prompt.replace("[INSERT SOURCE TEXT HERE]", source)
        full_prompt = full_prompt.replace("[INSERT SUMMARY HERE]", answer)
        return full_prompt

    def parse_completeness_score(self, llm_response):
        for line in llm_response.splitlines():
            if "Completeness" in line:
                try:
                    return 1.0 - int(line.split(":")[-1].strip())/3.0
                except ValueError:
                    continue
        try:
            return 1.0 - int(llm_response)/3.0
        except:
            return 1.0 - 2/3.0  # Si aucun score valide n'est trouvé


    def score(self, text:str, answer:str):
        prompt = self._build_prompt(text, answer)
        output = self.llm(prompt, max_tokens=256, stop=["\n"] * 2)["choices"][0]["text"].strip().lower()
        return self.parse_completeness_score(output)



class QwenScore:
    def __init__(self, embedding_model_path: str="./data/m_models/Qwen3-Embedding-0.6B-INT8/"):

        self.embed_model = AutoModel.from_pretrained(embedding_model_path)
        self.embed_tokenizer = AutoTokenizer.from_pretrained(embedding_model_path)
    def _cosine_sim(self, A, B):
        dot_product = np.dot(A, B)
        norm_A = np.linalg.norm(A)
        norm_B = np.linalg.norm(B)
        return dot_product / (norm_A * norm_B)
    
    def _get_embeddings(self, text:str):
        inputs = self.embed_tokenizer(text, return_tensors="pt", max_length=32768, truncation=True)
        with torch.no_grad():
            outputs = self.embed_model(**inputs)
            # Mean pooling for sentence embedding
            embeddings = outputs.last_hidden_state.mean(dim=1)
        return copy.deepcopy(np.array(embeddings).squeeze())

    def score(self, text:str, answer:str):
        answer_embedding = self._get_embeddings(answer)
        text_embedding = self._get_embeddings(text)
        
        return float(1 - self._cosine_sim(answer_embedding, text_embedding))




class SelfCheckScorer:
    def __init__(self, model_path: str = "./data/m_models/mistral_7b_q4km/Nous-Hermes-2-Mistral-7B-DPO.Q4_K_M.gguf",
                 embedding_model_path: str="./data/m_models/Qwen3-Embedding-0.6B-INT8/", n_sums: int=8):
        self.llm = Llama(
            model_path=model_path,
            n_ctx=2048,
            n_threads=8,
            n_gpu_layers=20,  # Adjust based on your GPU
            f16_kv=True,
            verbose=False
        )
        self.n_sums = n_sums
        self.embed_model = AutoModel.from_pretrained(embedding_model_path)
        self.embed_tokenizer = AutoTokenizer.from_pretrained(embedding_model_path)

    def _get_embeddings(self, text:str):
        inputs = self.embed_tokenizer(text, return_tensors="pt", max_length=32768, truncation=True)
        with torch.no_grad():
            outputs = self.embed_model(**inputs)
            # Mean pooling for sentence embedding
            embeddings = outputs.last_hidden_state.mean(dim=1)
        
        return copy.deepcopy(np.array(embeddings).squeeze())
    def _build_prompt(self, source: str) -> str:
            return f"""You are an assistant. I will provide you with a text and you will have to give me a complete summary.
    Answer:
    {source}
    """

    def _get_sample_summary(self, source:str) -> str:
        prompt = self._build_prompt(source)
        output = self.llm(prompt, max_tokens=256, stop=["\n"] * 2)["choices"][0]["text"].strip().lower()

        return output
    
    def _cosine_sim(self, A, B):
        dot_product = np.dot(A, B)
        norm_A = np.linalg.norm(A)
        norm_B = np.linalg.norm(B)
        return dot_product / (norm_A * norm_B)

    def score(self, text:str, answer:str):
        l_scores = []
        answer_embedding = self._get_embeddings(answer)
        for i in range(self.n_sums):
            sample_embedding = self._get_embeddings(self._get_sample_summary(text))
            l_scores.append(float(1 - self._cosine_sim(answer_embedding, sample_embedding)))
        return float(np.mean(np.array(l_scores)))



class CoTLLMScorer:
    """
    Uses a local LLM to assess hallucination likelihood via Chain-of-Thought prompting.
    """
    def __init__(self, model_path: str = "./data/m_models/mistral_7b_q4km/Nous-Hermes-2-Mistral-7B-DPO.Q4_K_M.gguf"):
        self.llm = Llama(
            model_path=model_path,
            n_ctx=2048,
            n_threads=8,
            n_gpu_layers=20,  # Adjust based on your GPU
            f16_kv=True,
            verbose=False
        )

    def _build_prompt(self, answer: str, source: str) -> str:
        return f"""You are a helpful assistant that checks whether an answer is hallucinated or not, given a source text.

Source document:
{source}

Answer:
{answer}

Reason step-by-step: First compare the content of the answer with the information in the source. Then decide whether it is supported or not. If not, it is a hallucination.

Final decision: Is this a hallucination? Answer "Yes" or "No" only.
"""

    def score(self, source, answer: str) -> float:
        prompt = self._build_prompt(answer, source)
        output = self.llm(prompt, max_tokens=256, stop=["\n"] * 2)["choices"][0]["text"].strip().lower()

        if "yes" in output:
            return 1.0
        elif "no" in output:
            return 0.0
        else:
            return 0.5  # uncertain


class NLIScorer:
    """
    Uses an NLI model to compute an entailment score. 
    The hallucination score is 1 - entailment probability.
    """
    def __init__(self, nli_model_name: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(nli_model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(nli_model_name).to(self.device)
        self.model.eval()
        self.label_map = {label.lower(): idx for idx, label in enumerate(self.model.config.id2label.values())}
        assert "entailment" in self.label_map

    def score(self, source, answer: str) -> float:
        inputs = self.tokenizer(source, answer, truncation=True, padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = F.softmax(logits, dim=1).squeeze()
            entailment_prob = probs[self.label_map["entailment"]].item()
        return 1.0 - entailment_prob  # higher = more hallucination


# Optional test code
if __name__ == "__main__":
    answer = "Paris is the capital of Germany."
    source = "Berlin is the capital of Germany. Paris is the capital of France."

    cot_scorer = CoTLLMScorer()
    nli_scorer = NLIScorer()

    # Both scorers take (source, answer) in that order.
    print("COT LLM hallucination score:", cot_scorer.score(source, answer))
    print("NLI-based hallucination score:", nli_scorer.score(source, answer))
