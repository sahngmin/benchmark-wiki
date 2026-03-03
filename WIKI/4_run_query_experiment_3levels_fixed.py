import torch
import json
import random
import itertools
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from collections import defaultdict
import argparse

matplotlib.use('Agg')

# ==========================================
# 0. 설정
# ==========================================
# 모델 선택
parser = argparse.ArgumentParser(description="Run Query Experiment with Fixed Sampling")
parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-Embedding-4B", help="Model name to use")
parser.add_argument("--source_file", type=str, default=None, help="Path to source result file for fixed queries")
parser.add_argument("--data_version", type=str, default="v9_cherry", help="Data version string (e.g., v9_cherry)")
args = parser.parse_args()

MODEL_NAME = args.model_name

# MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
# MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
# MODEL_NAME = "google/embeddinggemma-300m"
# MODEL_NAME = "intfloat/e5-mistral-7b-instruct"
# MODEL_NAME = "Snowflake/snowflake-arctic-embed-l"

MODEL_SHORT_NAME = MODEL_NAME.split("/")[-1]
DATA_VERSION = args.data_version

# 경로 설정
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOCAL_MODEL_PATH = os.path.join(MODELS_DIR, MODEL_SHORT_NAME)

# 로컬 모델 우선 사용
if os.path.exists(LOCAL_MODEL_PATH):
    MODEL_ID = LOCAL_MODEL_PATH
else:
    MODEL_ID = MODEL_NAME

# 현재 스크립트 위치 (WIKI 폴더)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 캐시 파일 경로
CACHE_DIR = f"embeddings_cache_{MODEL_SHORT_NAME}_{DATA_VERSION}"
# CACHE_DIR가 스크립트 실행 위치에 따라 다를 수 있으나, 보통 WIKI 내부에서 실행한다고 가정
# 안전하게 SCRIPT_DIR 기준으로 경로 설정
if not os.path.exists(CACHE_DIR):
    # 만약 CWD에 없으면 SCRIPT_DIR 확인
    if os.path.exists(os.path.join(SCRIPT_DIR, CACHE_DIR)):
        CACHE_DIR = os.path.join(SCRIPT_DIR, CACHE_DIR)

LOAD_FILE = os.path.join(CACHE_DIR, "corpus_embeddings_cherry.pt")

# [NEW] Source Result File for Fixed Sampling
# 이 파일에 있는 gt_indices와 query를 그대로 사용함
if args.source_file:
    SOURCE_RESULT_FILE = args.source_file
else:
    # 기본값 (Fallback)
    SOURCE_RESULT_REL_PATH = "results_experiments_Qwen3-Embedding-0.6B_v9_incremental_3levels/experiment_results_raw.json"
    SOURCE_RESULT_FILE = os.path.join(SCRIPT_DIR, SOURCE_RESULT_REL_PATH)

print(f"Using Source Query File: {SOURCE_RESULT_FILE}")


# 결과 저장 경로 (Fixed Suffix)
OUTPUT_DIR = f"results_experiments_{MODEL_SHORT_NAME}_{DATA_VERSION}_incremental_3levels_fixed"
# OUTPUT_DIR도 SCRIPT_DIR 기준일 수 있음
if not os.path.isabs(OUTPUT_DIR):
    OUTPUT_DIR = os.path.join(SCRIPT_DIR, OUTPUT_DIR)

os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "experiment_results_raw.json")

# 쿼리 생성 하이퍼파라미터
BATCH_SIZE = 8
TOP_K = 30
# 아래 파라미터들은 로딩하므로 실제로는 사용되지 않지만 기록용으로 남김
NUM_SAMPLES_PER_N = 30000
MIXING_STRATEGY = 'distant'

# 실험할 N 값들
N_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20]

print(f"=== Incremental Query Experiment (Fixed Sampling) ===")
print(f"Embedding File: {LOAD_FILE}")
print(f"Source Queries File: {SOURCE_RESULT_FILE}")
print(f"Output Directory: {OUTPUT_DIR}")
print(f"=======================================================")

# ==========================================
# 1. 저장된 데이터 및 모델 로드
# ==========================================
print("\n[1/5] Loading cached data...")
if not os.path.exists(LOAD_FILE):
    raise FileNotFoundError(f"Cached file not found: {LOAD_FILE}. Please run 'encode_corpus.py' first.")

data = torch.load(LOAD_FILE)
corpus_embeddings = data["corpus_embeddings"]
all_docs_titles = data["all_docs_titles"]
label_to_indices = data["label_to_indices"]

# 클러스터 정보
all_docs_clusters = data.get("all_docs_clusters")
cluster_to_indices = data.get("cluster_to_indices")
cluster_sim_matrix = data.get("cluster_sim_matrix")

# Role 정보 로드
all_docs_roles = data.get("all_docs_roles", [])
if not all_docs_roles:
    print("Warning: 'all_docs_roles' not found in data. Assuming all docs are 'positive'.")
    all_docs_roles = ["positive"] * len(all_docs_titles)

positive_indices = [i for i, role in enumerate(all_docs_roles) if role == 'positive']
print(f" -> Found {len(positive_indices)} positive documents out of {len(all_docs_titles)}.")

# Cluster -> Topic(Label) 매핑 생성 (Query Generation에는 안 쓰이지만 구조 유지)
print(" -> Building Cluster-to-Labels mapping...")
cluster_to_labels = defaultdict(list)
if all_docs_clusters is not None:
    for label, indices in label_to_indices.items():
        if not indices: continue
        has_positive = any(all_docs_roles[idx] == 'positive' for idx in indices)
        if not has_positive: continue
        first_doc_idx = indices[0]
        c_id = all_docs_clusters[first_doc_idx]
        cluster_to_labels[c_id].append(label)
    for c_id in cluster_to_labels:
        cluster_to_labels[c_id] = list(set(cluster_to_labels[c_id]))

if torch.cuda.is_available():
    corpus_embeddings = corpus_embeddings.to("cuda")

print("\n[2/5] Loading model...")
if "GritLM" in MODEL_ID or "gritlm" in MODEL_ID.lower():
    from model_utils import GritLMWrapper
    model = GritLMWrapper(MODEL_ID)
elif "promptriever" in MODEL_ID.lower():
    from model_utils import PromptrieverWrapper
    model = PromptrieverWrapper(MODEL_ID)
elif "llama-embed-nemotron-8b" in MODEL_ID:
    model = SentenceTransformer(
        MODEL_ID,
        trust_remote_code=True,
        model_kwargs={"attn_implementation": "flash_attention_2", "torch_dtype": torch.bfloat16},
        tokenizer_kwargs={"padding_side": "left"}
    )
else:
    model = SentenceTransformer(
        MODEL_ID,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        model_kwargs={"attn_implementation": "sdpa", 'torch_dtype': torch.bfloat16},
        trust_remote_code=True
    )

# ==========================================
# 2. Atomic Query Embeddings 계산 (For Relatedness Recalculation)
# ==========================================
print("\n[2.5/5] Pre-computing Atomic Query Embeddings for Relatedness Calculation...")
# 모델이 변경되었을 수 있으므로 항상 다시 계산하여 현재 모델 기준의 Relatedness를 구함
atomic_queries = [f"Tell me about '{t}'." for t in all_docs_titles]
atomic_query_embeddings = model.encode(
    atomic_queries,
    prompt_name="query",
    batch_size=BATCH_SIZE * 4,
    show_progress_bar=True,
    convert_to_tensor=True,
    normalize_embeddings=True
)

def calculate_relatedness(indices, embeddings):
    if len(indices) < 2: return 1.0
    vecs = embeddings[indices]
    sim_matrix = torch.mm(vecs, vecs.T)
    triu_indices = torch.triu_indices(len(indices), len(indices), offset=1)
    pairwise_sims = sim_matrix[triu_indices[0], triu_indices[1]]
    return pairwise_sims.mean().item()

# ==========================================
# 3. 쿼리 로드 (Fixed Sampling)
# ==========================================
print(f"\n[3/5] Loading Queries from {SOURCE_RESULT_FILE}...")

if not os.path.exists(SOURCE_RESULT_FILE):
    raise FileNotFoundError(f"Source result file not found: {SOURCE_RESULT_FILE}")

with open(SOURCE_RESULT_FILE, "r", encoding="utf-8") as f:
    source_data = json.load(f)

all_query_data = []
print(" -> Reconstructing queries and recalculating relatedness...")

# N_VALUES에 있는 N만 필터링해서 사용할 수도 있지만, 원본 파일 전체를 사용하는 것이 안전
# 단, 진행상황 표시를 위해 tqdm 사용
for entry in tqdm(source_data, desc="Loading Queries"):
    n = entry['n']
    # 만약 특정 N만 실험하고 싶다면 여기서 필터링 가능. 현재는 전체 로드.
    if n not in N_VALUES:
        continue
        
    gt_indices = entry['gt_indices']
    query_text = entry['query']
    q_type = entry['type']
    
    # Relatedness 재계산 (현재 모델 기준)
    rel_score = calculate_relatedness(gt_indices, atomic_query_embeddings)
    
    all_query_data.append({
        "gt_indices": gt_indices,
        "n": n,
        "type": q_type,
        "query": query_text,
        "relatedness": rel_score
    })

print(f" -> Loaded {len(all_query_data)} queries.")

# ==========================================
# 4. 검색 수행
# ==========================================
print("\n[4/5] Retrieving...")
queries_text = [q['query'] for q in all_query_data]
query_embeddings = model.encode(
    queries_text, 
    prompt_name="query", 
    batch_size=BATCH_SIZE, 
    show_progress_bar=True, 
    convert_to_tensor=True
)

SIMILARITY_BATCH_SIZE = 500  
all_top_k_indices = []

for start_idx in tqdm(range(0, len(query_embeddings), SIMILARITY_BATCH_SIZE), desc="Similarity Search"):
    end_idx = min(start_idx + SIMILARITY_BATCH_SIZE, len(query_embeddings))
    batch_queries = query_embeddings[start_idx:end_idx]
    
    # [FIX] Ensure dtype compatibility between query and corpus embeddings
    # Some models produce float32/float16/bfloat16, while corpus might be different.
    if batch_queries.dtype != corpus_embeddings.dtype:
        # Convert queries to corpus dtype (usually more efficient if corpus is large)
        # But if corpus is bfloat16 and query is float16, conversion might be tricky depending on device support.
        # Safe bet: convert to float32 if mismatched, or just cast query to corpus dtype.
        batch_queries = batch_queries.to(dtype=corpus_embeddings.dtype)
        
    batch_similarity = model.similarity(batch_queries, corpus_embeddings)
    _, batch_indices = torch.topk(batch_similarity, k=TOP_K)
    all_top_k_indices.append(batch_indices.cpu())
    del batch_similarity, batch_indices
    torch.cuda.empty_cache()

top_k_indices = torch.cat(all_top_k_indices, dim=0).numpy().tolist()

# ==========================================
# 5. 결과 저장 및 분석
# ==========================================
print("\n[5/5] Analyzing & Plotting...")
final_results = []

for i, q_data in enumerate(all_query_data):
    retrieved_ids = top_k_indices[i]
    gt_ids = q_data['gt_indices']
    gt_ranks = []
    for gt in gt_ids:
        try:
            rank = retrieved_ids.index(gt) + 1
        except ValueError:
            rank = -1
        gt_ranks.append(rank)
    
    q_data["retrieved_indices"] = retrieved_ids
    q_data["gt_ranks"] = gt_ranks
    final_results.append(q_data)

# 결과 저장
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(final_results, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.float32, float)) else x)

# 메트릭 계산
metrics = {}
def calc_recall(results, k):
    count = 0
    success = 0
    for r in results:
        count += 1
        if all(0 < rank <= k for rank in r['gt_ranks']):
            success += 1
    return success / count if count > 0 else 0

intra_topic_rels = []
inter_topic_rels = []
inter_cluster_rels = []

intra_topic_r20s = []
inter_topic_r20s = []
inter_cluster_r20s = []

print("=== Metrics Summary ===")
for n in N_VALUES:
    n_results = [r for r in final_results if r['n'] == n]
    
    intra_t = [r for r in n_results if r['type'] == 'intra_topic']
    inter_t = [r for r in n_results if r['type'] == 'inter_topic']
    inter_c = [r for r in n_results if r['type'] == 'inter_cluster']
    
    r20_intra_t = calc_recall(intra_t, 20)
    r20_inter_t = calc_recall(inter_t, 20)
    r20_inter_c = calc_recall(inter_c, 20)
    
    rel_intra_t = np.mean([r['relatedness'] for r in intra_t]) if intra_t else 0
    rel_inter_t = np.mean([r['relatedness'] for r in inter_t]) if inter_t else 0
    rel_inter_c = np.mean([r['relatedness'] for r in inter_c]) if inter_c else 0
    
    metrics[f'N={n}_intra_topic_R@20'] = r20_intra_t
    metrics[f'N={n}_inter_topic_R@20'] = r20_inter_t
    metrics[f'N={n}_inter_cluster_R@20'] = r20_inter_c
    
    intra_topic_rels.append(rel_intra_t)
    inter_topic_rels.append(rel_inter_t)
    inter_cluster_rels.append(rel_inter_c)
    
    intra_topic_r20s.append(r20_intra_t)
    inter_topic_r20s.append(r20_inter_t)
    inter_cluster_r20s.append(r20_inter_c)
    
    print(f"N={n} | Intra-Topic: {r20_intra_t:.3f} (Rel:{rel_intra_t:.2f}) | Inter-Topic: {r20_inter_t:.3f} (Rel:{rel_inter_t:.2f}) | Inter-Cluster: {r20_inter_c:.3f} (Rel:{rel_inter_c:.2f})")

# 그래프 그리기
fig, ax = plt.subplots(figsize=(12, 8))

x = N_VALUES[1:] # 2, 3, 4, 5, 6, 7

intra_r20_slice = intra_topic_r20s[1:]
inter_topic_r20_slice = inter_topic_r20s[1:]
inter_cluster_r20_slice = inter_cluster_r20s[1:]

intra_rel_slice = intra_topic_rels[1:]
inter_topic_rel_slice = inter_topic_rels[1:]
inter_cluster_rel_slice = inter_cluster_rels[1:]

ax.plot(x, intra_r20_slice, marker='o', color='#1f77b4', label='Intra-Topic (Same Topic)', linewidth=2)
ax.plot(x, inter_topic_r20_slice, marker='^', color='#2ca02c', label='Inter-Topic (Same Cluster, Diff Topics)', linewidth=2)
ax.plot(x, inter_cluster_r20_slice, marker='s', color='#d62728', label='Inter-Cluster (Diff Clusters)', linewidth=2)

n1_score = intra_topic_r20s[0]
ax.axhline(y=n1_score, color='gray', linestyle='--', linewidth=1.5, label=f'Single Doc Performance (N=1): {n1_score:.3f}')

for i, n in enumerate(x):
    ax.text(n, intra_r20_slice[i] + 0.02, f"Rel:{intra_rel_slice[i]:.2f}", 
            ha='center', va='bottom', fontsize=8, color='#1f77b4', fontweight='bold')
    ax.text(n, inter_topic_r20_slice[i] + 0.02, f"Rel:{inter_topic_rel_slice[i]:.2f}", 
            ha='center', va='bottom', fontsize=8, color='#2ca02c', fontweight='bold')
    ax.text(n, inter_cluster_r20_slice[i] - 0.04, f"Rel:{inter_cluster_rel_slice[i]:.2f}", 
            ha='center', va='top', fontsize=8, color='#d62728', fontweight='bold')

ax.set_xlabel('Number of Documents in Query (N)')
ax.set_ylabel('Strict Recall @ 20')
ax.set_title(f'Multi-Document Retrieval: Recall vs N (3-Level Granularity)\nModel: {MODEL_SHORT_NAME} (Fixed Sampling)')
ax.set_xticks(x)
ax.set_ylim(-0.1, 1.1)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'incremental_recall_3levels.png'))
plt.close()

with open(os.path.join(OUTPUT_DIR, "metrics_summary.json"), "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\nDone. Plot saved to '{OUTPUT_DIR}/incremental_recall_3levels.png'")

