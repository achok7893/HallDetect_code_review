# -*- coding: utf-8 -*-
import subprocess
import sys

jobs = [
    ["python", "job_cfs_vs_baselines_llm_mistral_datasets_falsesim_tofueval_cnndm_pubmedqa.py"],
    ["python", "job_cfs_vs_baselines_llm_llama_datasets_falsesim_tofueval_cnndm_pubmedqa.py"],
    ["python", "job_cfs_vs_baselines_llm_gemma_datasets_falsesim_tofueval_cnndm_pubmedqa.py"],
]

for job in jobs:
    print(f"Running: {' '.join(job)}")
    result = subprocess.run(job)

    if result.returncode != 0:
        print(f"Job failed: {' '.join(job)}")
        sys.exit(result.returncode)

print("All jobs finished successfully.")
