import os
import subprocess
import argparse
import sys
import shutil

# ==========================================
# Configuration
# ==========================================
MODELS = [
    # "Qwen/Qwen3-Embedding-0.6B",
    # "Qwen/Qwen3-Embedding-4B",
    # "Snowflake/snowflake-arctic-embed-l",
    # "intfloat/e5-mistral-7b-instruct",
    # "google/embeddinggemma-300m",
    # "nvidia/llama-embed-nemotron-8b",
    # "GritLM/GritLM-7B",
    "samaya-ai/promptriever-llama3.1-8b-instruct-v1",
]

BASE_MODEL = "Qwen/Qwen3-Embedding-0.6B"
BASE_MODEL_SHORT = BASE_MODEL.split("/")[-1]

# Cherry Pick Model is Qwen-4B (as per user request)
CHERRY_PICK_MODEL = "Qwen/Qwen3-Embedding-4B"
CHERRY_PICK_MODEL_SHORT = CHERRY_PICK_MODEL.split("/")[-1]

# Query Generation Model is Qwen-0.6B
QUERY_GEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QUERY_GEN_MODEL_SHORT = QUERY_GEN_MODEL.split("/")[-1]

BASE_DATA_VERSION = "v9"
DATA_VERSION = f"{BASE_DATA_VERSION}_cherry"

# Directories
WIKI_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(WIKI_DIR, "RESULTS_with_HARDNEGATIVE")

# The generation script produces results in this directory
GEN_RESULT_DIR_NAME = f"results_experiments_{QUERY_GEN_MODEL_SHORT}_{DATA_VERSION}_incremental_3levels"
GEN_RESULT_DIR = os.path.join(WIKI_DIR, GEN_RESULT_DIR_NAME)
GEN_QUERY_FILE = os.path.join(GEN_RESULT_DIR, "experiment_results_raw.json")

os.makedirs(RESULTS_DIR, exist_ok=True)

# Scripts
SCRIPT_INSTALL = os.path.join(WIKI_DIR, "1_install_topics.py")
SCRIPT_ENCODE = os.path.join(WIKI_DIR, "2_encode_corpus.py")
SCRIPT_CHERRY = os.path.join(WIKI_DIR, "3_run_cherry_pick_prompt.py")
SCRIPT_GEN_EXP = os.path.join(WIKI_DIR, "4_run_query_experiment_3levels.py") 
SCRIPT_FIXED_EXP = os.path.join(WIKI_DIR, "4_run_query_experiment_3levels_fixed.py")
SCRIPT_PLOT_RESULTS = os.path.join(WIKI_DIR, "plot_combined_results.py")
SCRIPT_PLOT_RELATEDNESS = os.path.join(WIKI_DIR, "plot_combined_relatedness.py")

# ==========================================
# Helpers
# ==========================================
def run_command(command, description):
    print(f"\n[Running] {description}")
    print(f"Command: {' '.join(command)}")
    try:
        subprocess.check_call(command)
        print(f"[Success] {description}")
    except subprocess.CalledProcessError as e:
        print(f"[Error] Failed to run {description}: {e}")
        sys.exit(1)

def move_results(model_name, is_base_gen=False):
    model_short = model_name.split("/")[-1]
    if is_base_gen:
        # 4_run_query_experiment_3levels.py saves to this dir
        src_dir_name = f"results_experiments_{model_short}_{DATA_VERSION}_incremental_3levels"
    else:
        # 4_run_query_experiment_3levels_fixed.py saves to this dir
        src_dir_name = f"results_experiments_{model_short}_{DATA_VERSION}_incremental_3levels_fixed"
    
    src_path = os.path.join(WIKI_DIR, src_dir_name)
    dst_path = os.path.join(RESULTS_DIR, src_dir_name)
    
    if os.path.exists(src_path):
        print(f"Moving results from {src_path} to {dst_path}")
        if os.path.exists(dst_path):
            shutil.rmtree(dst_path)
        shutil.move(src_path, dst_path)
        return dst_path
    else:
        # Check if it's already in RESULTS_DIR
        if os.path.exists(dst_path):
            return dst_path
        print(f"[Warning] Result directory not found at {src_path}")
        return None

# ==========================================
# Main Pipeline
# ==========================================
def main():
    # Ensure we are running from the script directory to match relative path expectations of subprocesses
    os.chdir(WIKI_DIR)
    
    print("=== Starting Full Benchmark Pipeline ===")
    print(f"Working Directory: {os.getcwd()}")
    print(f"Models: {MODELS}")
    print(f"Cherry Pick Model: {CHERRY_PICK_MODEL}")
    print(f"Query Gen Model: {QUERY_GEN_MODEL}")
    
    # # ------------------------------------------
    # # Step 0: Install Topics (Data Preparation)
    # # ------------------------------------------
    # print(f"\n>>> Step 0: Install Topics (Data Preparation)")
    # # Creates data/dbpedia_style_400topics_{BASE_DATA_VERSION}.jsonl
    # run_command(
    #     ["python", SCRIPT_INSTALL, "--data_version", BASE_DATA_VERSION, "--output_dir", "./data"],
    #     "Installing Topics (Dataset Filtering)"
    # )

    # # ------------------------------------------
    # # Step 1: Cherry Pick Preparation (Qwen-4B)
    # # ------------------------------------------
    # print(f"\n>>> Step 1: Cherry Pick Preparation (using {CHERRY_PICK_MODEL})")
    
    # # 1.1 Encode Corpus (Original)
    # # Creates embeddings_cache_Qwen3-Embedding-4B_{BASE_DATA_VERSION}/corpus_embeddings.pt
    # run_command(
    #     ["python", SCRIPT_ENCODE, "--model_name", CHERRY_PICK_MODEL, "--data_version", BASE_DATA_VERSION],
    #     f"Encoding Corpus (Original) for {CHERRY_PICK_MODEL}"
    # )
    
    # # 1.2 Cherry Pick
    # # Creates {BASE_DATA_VERSION}_cherry.jsonl and {BASE_DATA_VERSION}/corpus_embeddings_cherry.pt
    # run_command(
    #     ["python", SCRIPT_CHERRY, "--model_name", CHERRY_PICK_MODEL, "--data_version", BASE_DATA_VERSION],
    #     f"Cherry Picking for {CHERRY_PICK_MODEL}"
    # )

    # ------------------------------------------
    # Step 2: Encode Cherry Corpus for ALL Models
    # ------------------------------------------
    print(f"\n>>> Step 2: Encode Cherry Corpus ({DATA_VERSION}) for ALL Models")
    for model in MODELS:
        # Creates embeddings_cache_{model}_{DATA_VERSION}/corpus_embeddings_cherry.pt
        run_command(
            ["python", SCRIPT_ENCODE, "--model_name", model, "--data_version", DATA_VERSION],
            f"Encoding Cherry Corpus for {model}"
        )

    # ------------------------------------------
    # Step 3: Query Generation Experiment (Qwen-0.6B)
    # ------------------------------------------
    print(f"\n>>> Step 3: Query Generation Experiment (using {QUERY_GEN_MODEL})")
    # Using 4_run_query_experiment_3levels.py
    run_command(
        ["python", SCRIPT_GEN_EXP, "--model_name", QUERY_GEN_MODEL, "--data_version", DATA_VERSION],
        f"Generation Experiment for {QUERY_GEN_MODEL}"
    )
    
    # Move results
    gen_result_final_path = move_results(QUERY_GEN_MODEL, is_base_gen=True)
    if not gen_result_final_path:
        print("[Error] Generation result path missing. Aborting.")
        sys.exit(1)
        
    query_file_path = os.path.join(gen_result_final_path, "experiment_results_raw.json")
    if not os.path.exists(query_file_path):
        print(f"[Error] Query file not found at {query_file_path}")
        sys.exit(1)

    print(f"Source Query File: {query_file_path}")

    # ------------------------------------------
    # Step 4: Fixed Experiments for ALL Models
    # ------------------------------------------
    print(f"\n>>> Step 4: Fixed Experiments for ALL Models")
    
    for model in MODELS:
        # We run Fixed Experiment for ALL models, including the Generation Model (to ensure consistency in results format and full pool evaluation if needed)
        # Note: 4_fixed.py uses the full pool (corpus_embeddings_cherry.pt) without positive-only filtering, 
        # while 4_3levels.py (Gen) uses positive-only filtering. 
        # So running Fixed for Gen Model gives us Full Pool performance metrics for the same queries.
        
        print(f"\nRunning Fixed Experiment for: {model}")
        run_command(
            ["python", SCRIPT_FIXED_EXP, "--model_name", model, "--source_file", query_file_path, "--data_version", DATA_VERSION],
            f"Fixed Experiment for {model}"
        )
        move_results(model, is_base_gen=False)

    # ------------------------------------------
    # Step 5: Plotting
    # ------------------------------------------
    print("\n>>> Step 5: Generating Plots")
    
    # Plot Combined Results (Recall vs N)
    run_command(["python", SCRIPT_PLOT_RESULTS], "Plotting Combined Results")
    
    # Plot Relatedness Analysis
    run_command(["python", SCRIPT_PLOT_RELATEDNESS], "Plotting Relatedness Analysis")

    print("\n=== Benchmark Pipeline Completed Successfully ===")
    print(f"Results are stored in: {RESULTS_DIR}")

if __name__ == "__main__":
    main()
