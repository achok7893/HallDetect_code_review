from huggingface_hub import hf_hub_download
import os


def download_file_from_huggingface(repo_id:str, filename:str, local_dir:str):
    os.makedirs(local_dir, exist_ok=True)
    # Download the file
    print(f"Downloading {filename} to {local_dir}...")
    hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=local_dir
    )
    print(f"Download {filename} complete!")

if __name__=="__main__":

    download_file_from_huggingface(repo_id="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
                                   filename="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
                                   local_dir="./data/m_models/llama_3_1_8b")

    download_file_from_huggingface(repo_id="bartowski/gemma-2-9b-it-GGUF",
                                   filename="gemma-2-9b-it-Q4_K_M.gguf",
                                   local_dir="./data/m_models/gemma_2_9b")
