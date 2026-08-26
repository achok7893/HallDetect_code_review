# -*- coding: utf-8 -*-

from src.load_dataset import load_tofueval, load_mturk_cnndm, load_falsesum_dataset, load_pubmedqa_dataset
from src.modules.hallucination_scorers import Baseline_scorers
from src.modules.cfs_score import HallucinationScorer
import pickle
import pickle
import time
import logging
import traceback
import subprocess
import os
from datetime import datetime 
import random
import random
from typing import Dict, List, Any, Optional

def get_shuffled_subset(data_dict: Dict[str, List[Any]], n_obs: Optional[int] = None) -> Dict[str, List[Any]]:
    """
    Shuffles the lists within a dictionary in parallel and then returns a
    subset limited by 'n_obs'. If 'n_obs' is None, the entire shuffled
    dataset is returned.

    Args:
        data_dict: A dictionary where all values are lists of the same length.
        n_obs: The maximum number of observations (elements) to return.
               If None, no limit is applied. Must be >= 1 if not None.

    Returns:
        A new dictionary containing the shuffled and optionally truncated subset of data.
    """
    if not data_dict:
        return {}

    # 1. Get keys and the list of lists (values)
    keys = list(data_dict.keys())
    lists_to_process = [data_dict[key] for key in keys]

    # Check for consistency and length
    if not lists_to_process or not lists_to_process[0]:
        return {}

    list_length = len(lists_to_process[0])
    if not all(len(lst) == list_length for lst in lists_to_process):
        raise ValueError("All lists in the dictionary must have the same length for parallel processing.")

    # 2. Determine the actual number of observations to take
    if n_obs is None:
        actual_limit = list_length
        print(f"No limit specified (n_obs=None). Returning all {list_length} observations.")
    elif n_obs <= 0:
        print("Requested n_obs is 0 or less. Returning empty subset.")
        return {key: [] for key in keys}
    else:
        # Limit by the smaller of the requested n_obs or the total list length
        actual_limit = min(n_obs, list_length)
        print(f"Requested observations: {n_obs}. Actual observations returned: {actual_limit}.")

    # 3. Combine the lists into a list of tuples (pairs)
    combined_data = list(zip(*lists_to_process))

    # 4. Shuffle the combined list IN-PLACE
    random.shuffle(combined_data)

    # 5. Truncate the shuffled list to the desired limit (actual_limit)
    truncated_data = combined_data[:actual_limit]

    # 6. Unzip the shuffled and truncated data back into separate lists
    if not truncated_data:
        return {key: [] for key in keys}

    shuffled_and_limited_lists = list(zip(*truncated_data))

    # 7. Build and return the new dictionary
    subset_dict = {}
    for i, key in enumerate(keys):
        subset_dict[key] = list(shuffled_and_limited_lists[i])

    return subset_dict


def launch_thermal_monitor():
    script_path = os.path.join("src", "generic_modules_ao", "control_hardware_temp.py")
    process = subprocess.Popen(["python", script_path])
    pid = process.pid
    print(f"THERMAL CONTROL LAUNCHED PID {pid}")
    return pid


# Setup logger
timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]  # Drop the last 3 digits to get milliseconds instead of microseconds

logging.basicConfig(filename=f"./logs/timing_{timestamp}.log", level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")



if __name__=="__main__":

    # Number of observations to evaluate per dataset.
    # None = full dataset; override with HALLDETECT_N_OBS=<int> for a quick run.
    import os as _os
    _n = _os.environ.get("HALLDETECT_N_OBS")
    nb_limit_observations = int(_n) if _n else None

    logging.info("Loading datasets")
    exp_names_datasets = [("20260125_baselines_llama_tofueval",load_tofueval),
                          ("20260125_baselines_llama_cnndm", load_mturk_cnndm),
                          ("20260125_baselines_llama_falsesum", load_falsesum_dataset),
                          ("20260125_baselines_llama_pubmedqa", load_pubmedqa_dataset)]

    logging.info("datasets loaded")
    
    
    baseline_scorer = Baseline_scorers(model_path="./data/m_models/Meta-Llama-3.1-8B-Instruct-GGUF/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf")
    cfs_scorer = HallucinationScorer(model_path= "./data/m_models/Meta-Llama-3.1-8B-Instruct-GGUF/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf")

    logging.info("Models loaded")
    #logging.info(f"THERMAL CONTROL LAUNCHED PID {launch_thermal_monitor()}")

    for exp_name, dataset_loader in exp_names_datasets:
        evaluation_dataset = dataset_loader()
        evaluation_dataset = get_shuffled_subset(evaluation_dataset, n_obs=nb_limit_observations)
        baseline_scores = []
        logging.info(F"EXP NAME {exp_name} STARTING NOW")

        with open(f"./data/e_exp/{exp_name}_source_text_.tofueval", "wb") as f:
            pickle.dump(evaluation_dataset, f)

        for i in range(len(evaluation_dataset["documents"])):
            try:
                logging.info(f"PROCESSING {i} STARTED")
                start_ = time.time()
                score_llm_cot = baseline_scorer.score_cot(evaluation_dataset["documents"][i], evaluation_dataset["responses"][i])
                end_llm_cot = time.time()
                logging.info(f"COT ENDED - SELFCHECK STARTING")
                score_selfcheck = baseline_scorer.score_selfcheck(evaluation_dataset["documents"][i], evaluation_dataset["responses"][i])
                end_selfcheck = time.time()
                logging.info(f"SELFCHECK ENDED - QWEN STARTING")
                score_qwen = baseline_scorer.score_qwen(evaluation_dataset["documents"][i], evaluation_dataset["responses"][i])
                end_qwen = time.time()
                logging.info(f"QWEN ENDED - CFS STARTING")
                score_geval = baseline_scorer.score_geval(evaluation_dataset["documents"][i], evaluation_dataset["responses"][i])
                end_geval = time.time()

                cfs_score_ = cfs_scorer.score({"source": evaluation_dataset["documents"][i],"response": evaluation_dataset["responses"][i]})
                end_cfs_score = time.time()
                score_nli = baseline_scorer.score_nli(evaluation_dataset["documents"][i], evaluation_dataset["responses"][i])
                end_nli = time.time()
                baseline_scores.append({"score_llm_cot":score_llm_cot,
                                        "score_selfcheck":score_selfcheck,
                                        "score_qwen" : score_qwen, 
                                        "score_geval": score_geval,
                                        "cfs_score":cfs_score_,
                                        "nli_score": score_nli,
                                "process_time_llm_cot":end_llm_cot - start_,
                                "process_time_selfcheck": end_selfcheck - end_llm_cot,
                                "process_time_qwen": end_qwen - end_selfcheck,
                                "process_time_geval": end_geval - end_qwen,
                                "process_time_cfs": end_cfs_score - end_geval,
                                "process_time_nli": end_nli - end_cfs_score})
                
                with open(f"./data/e_exp/{exp_name}_cfs_scores.pkl", "wb") as f:
                    pickle.dump(baseline_scores, f)
                
            except Exception as e:
                full_error_message = traceback.format_exc()
                logging.info(f"ERROR at {i}")
                logging.error(full_error_message)
                baseline_scores.append(None) 