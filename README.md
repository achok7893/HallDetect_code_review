# HallDetect

**Reference-free, black-box hallucination detection via decomposed contrastive entailment.**

HallDetect is the reference implementation of the **`FED_score`** (Factuality
Entailment Decomposition score) from the paper *"Decomposed Entailment for
Factuality Checking and Hallucination Detection"* (Oukelmoun, Semmar & de
Chalendar). It decides whether a generated **response** is *faithful* to a
given **source** document, and — unlike an opaque scalar — returns a
**claim → evidence-span audit trail** explaining every decision.

It is designed to be *frugal*: all components run under 4-bit quantization on a
single consumer GPU (e.g. an RTX 3060/4060), with a sub-1 GB NLI verifier. No
proprietary API is required, so audited text never leaves your machine.

---

## How it works

HallDetect separates **generative** claim extraction from **discriminative**
verification, in four phases:

1. **Atomic claim extraction (Phase I).** A local 4-bit LLM (Llama-3.1-8B,
   Gemma-2-9B, or Mistral-7B) decomposes the response `R` into atomic claims
   `{c_1, …, c_n}` with a copy-faithful prompt.
2. **Multi-scale chunking (Phase II).** The source `D` is split into contiguous
   whole-sentence groups at granularities `m ∈ {1, 2, 4, 8, 16}`, forming a
   context library `K` (`|K| ≤ 31`).
3. **Contrastive NLI verification (Phase III).** A DeBERTa-v3-large NLI model
   scores each claim against every chunk. For each claim, the best-entailing and
   best-contradicting chunks are chosen **independently**:

   ```
   Score(c_i) = max_k P(Entailment | k, c_i) − max_k P(Contradiction | k, c_i)   ∈ [−1, 1]
   ```

4. **Asymmetric aggregation (Phase IV).**

   ```
   G = geometric_mean({Score(c_i)})   if all Score(c_i) > 0
   G = 0                              otherwise          (one net contradiction flags R)
   FED_score = 1 − G
   ```

   A response is flagged **hallucinated** when `FED_score ≥ 0.5` (fixed threshold,
   no per-dataset tuning).

The subtraction of the contradiction term is what separates *active* factual
inversions (a chunk refutes the claim → `Score < 0`) from merely *unsupported*
additions (no chunk entails it → `Score ≈ 0`).

## Results (headline)

On **QAGS-CNN/DM** (primary benchmark), F1 for the hallucinated class at a fixed
0.5 threshold, all backbones 4-bit quantized:

| Method       | Mistral-7B | Llama-3.1-8B | Gemma-2-9B |
|--------------|:----------:|:------------:|:----------:|
| LLM CoT      |   0.586    |    0.321     |   0.589    |
| SelfCheck    |   0.731    |    0.686     |   0.725    |
| **HallDetect** | **0.762** |  **0.734**  | **0.771**  |

HallDetect wins on 3 of 4 benchmarks under matched budgets and stays far more
stable across backbones than generative CoT judges. See the paper for the full
tables (TofuEval, FalseSum, PubMedQA).

---

## Repository structure

```
HallDetect/
├── halldetect/                 # Clean public API  (from halldetect import HallDetect)
├── demo.py                     # Minimal single-pair demo (paper's worked example)
├── cli.py                      # Command-line scorer
├── download_models.py          # Fetch all required models into data/m_models/
├── prep_job1_download_set_directories.py   # (legacy) extractor download helper
├── job_launcher.py             # Runs all three benchmark jobs
├── job_cfs_vs_baselines_llm_{mistral,llama,gemma}_*.py   # Full experiments
├── src/
│   ├── load_dataset.py         # QAGS-CNN/DM, TofuEval, FalseSum, PubMedQA loaders
│   ├── modules/
│   │   ├── cfs_score.py        # ★ FED_score / HallDetect core (Phases I–IV)
│   │   ├── hallucination_scorers.py   # Baselines: CoT, SelfCheck, QwenScore, NLI-Only, G-Eval
│   │   ├── llm_bert.py
│   │   └── embed2kde.py
│   └── generic_modules_ao/
│       ├── ml_evaluation_metrics.py   # Precision / Recall / F-beta / AUROC
│       └── control_hardware_temp.py   # Optional thermal monitor
└── data/
    └── e_exp/                  # Pre-computed experiment result pickles
```

## Installation

Requires Python ≥ 3.9.

```bash
git clone https://github.com/achok7893/HallDetect.git
cd HallDetect
python -m venv .venv && source .venv/bin/activate    # optional
pip install -r requirements.txt
# or install the package: pip install -e .
```

**GPU note.** `llama-cpp-python` installs as a CPU build by default. For GPU
offload of the extractor, install a CUDA build, e.g.:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install --force-reinstall --no-cache-dir llama-cpp-python
```

Then pass `n_gpu_layers=-1` (offload all) to the scorer.

## Download the models

```bash
python download_models.py            # extractors + NLI + embedding model
python download_models.py --only mistral nli    # just what you need
python download_models.py --list
```

Models land in `data/m_models/`. You only need **one** extractor to get started
(e.g. `mistral`) plus the `nli` verifier.

## Quickstart

### Python API

```python
from halldetect import HallDetect

scorer = HallDetect(
    model_path="./data/m_models/mistral_7b_q4km/Nous-Hermes-2-Mistral-7B-DPO.Q4_K_M.gguf",
    n_gpu_layers=0,   # set -1 for full GPU offload with a CUDA build
)

result = scorer.score_pair(
    source="The Eiffel Tower is located in Paris, France.",
    response="The Eiffel Tower is in Berlin.",
)

print(result["fed_score"])        # e.g. 1.0
print(result["is_hallucinated"])  # True
for row in result["audit_trail"]:
    print(row["verdict"], row["score"], row["claim"])
```

### Command line

```bash
python cli.py --source "Paris is in France." --response "Paris is in Germany."
python cli.py --source-file article.txt --response-file summary.txt --json
```

### Demo (reproduces the paper's audit-trail example)

```bash
python demo.py
```

## Output format

`score()` / `score_pair()` returns a dict:

| Key               | Meaning                                                        |
|-------------------|----------------------------------------------------------------|
| `fed_score`       | `float ∈ [0,1]` — hallucination score (`halluc_score` is an alias) |
| `is_hallucinated` | `bool` — `fed_score ≥ threshold`                                |
| `claims`          | `list[str]` — extracted atomic claims (Phase I)                |
| `score_per_claim` | `list[float]` — `Score(c_i) ∈ [−1,1]`                          |
| `audit_trail`     | `list[dict]` — per claim: best E/C spans, `P(E)`, `P(C)`, verdict |
| `error`           | `str` or `None`                                                |

## Reproducing the experiments

The `job_*` scripts run HallDetect against all baselines on the four benchmarks
and write result pickles to `data/e_exp/`. Place the datasets under
`data/p_public/` (see `src/load_dataset.py` for the expected file layout), then:

```bash
python job_launcher.py                       # all three backbones, full datasets
HALLDETECT_N_OBS=20 python job_cfs_vs_baselines_llm_mistral_*.py   # quick smoke run
```

Metrics (Precision, Recall, F-beta, AUROC, PR curves) are computed by
`src/generic_modules_ao/ml_evaluation_metrics.py`.

## Hardware & frugality

HallDetect issues **one** generative pass (over the short response only) and
delegates all source verification to the 435M DeBERTa encoder (`< 1 GB` VRAM,
one non-autoregressive pass per claim–chunk pair, `≤ 31·n` passes). The long
source document is never placed in a generative context.

## Limitations & responsible use

HallDetect measures **intrinsic** faithfulness (consistency with the *supplied*
source), not real-world truth, and does not do extrinsic fact-checking against
world knowledge. It is a research tool, **not** a certified safety system: a high
`FED_score` should support, not replace, human oversight in decision-critical
settings. The main residual error mode is coreference during extraction (a
pronoun cut from its antecedent). See the paper's *Limitations* section.

## Citation

```bibtex
@article{oukelmoun2026halldetect,
  title   = {Decomposed Entailment for Factuality Checking and Hallucination Detection},
  author  = {Oukelmoun, Achir and Semmar, Nasredine and de Chalendar, Ga\"el},
  year    = {2026}
}
```

## License

Released **for research use only**, consistent with the paper and with the
licenses of the underlying datasets and models. See [LICENSE](LICENSE).
