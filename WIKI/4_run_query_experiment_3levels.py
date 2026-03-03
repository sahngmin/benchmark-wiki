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
parser = argparse.ArgumentParser(description="Run Query Generation Experiment (Positive Only Pool)")
parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-Embedding-0.6B", help="Model name to use")
parser.add_argument("--data_version", type=str, default="v9_cherry", help="Data version string (e.g., v9_cherry)")
args = parser.parse_args()

MODEL_NAME = args.model_name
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
if not os.path.exists(CACHE_DIR):
    if os.path.exists(os.path.join(SCRIPT_DIR, CACHE_DIR)):
        CACHE_DIR = os.path.join(SCRIPT_DIR, CACHE_DIR)

# Qwen-0.6B 등의 Query Gen 모델은 Cherry Picked 데이터를 사용하여 인코딩된 결과를 읽어야 함
# 이때 2_encode_corpus.py가 v9_cherry로 실행되었다면 아래 경로에 파일이 생성됨
LOAD_FILE = os.path.join(CACHE_DIR, "corpus_embeddings_cherry.pt")

# 결과 저장 경로
# 이 파일은 Generation 결과를 담고 있으며, 다른 모델들의 Fixed 실험 소스로 사용됨
OUTPUT_DIR = f"results_experiments_{MODEL_SHORT_NAME}_{DATA_VERSION}_incremental_3levels"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "experiment_results_raw.json")

# 쿼리 생성 하이퍼파라미터
BATCH_SIZE = 8
TOP_K = 30
NUM_SAMPLES_PER_N = 10000

# Mixing 전략 ('random' or 'distant')
MIXING_STRATEGY = 'distant' 

# N-Tuple 쿼리 템플릿
TEMPLATES = {
    1: [
        "Tell me about '{t[0]}'.",
        "Summarize '{t[0]}'.",
        "What is '{t[0]}'?",
        "Provide details on '{t[0]}'."
    ],
    2: [
        "Tell me about '{t[0]}' and '{t[1]}'.",
        "Summarize details of '{t[0]}' and '{t[1]}'.",
        "What is the common relationship between '{t[0]}' and '{t[1]}'.",
        "Compare and contrast '{t[0]}' with '{t[1]}'."
    ],
    3: [
        "Tell me about '{t[0]}', '{t[1]}', and '{t[2]}'.",
        "Explain the connection between '{t[0]}', '{t[1]}', and '{t[2]}'.",
        "Summarize '{t[0]}', '{t[1]}', and '{t[2]}'."
    ],
    4: [
        "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', and '{t[3]}'.",
        "Provide an overview of '{t[0]}', '{t[1]}', '{t[2]}', and '{t[3]}'.",
        "How are '{t[0]}', '{t[1]}', '{t[2]}', and '{t[3]}' related?"
    ],
    5: [
        "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', and '{t[4]}'.",
        "Summarize the following topics: '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', and '{t[4]}'.",
        "What do '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', and '{t[4]}' have in common?"
    ],
    6: [
        "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', and '{t[5]}'.",
        "Summarize the following: '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', and '{t[5]}'.",
        "Explain the relationship between '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', and '{t[5]}'."
    ],
    7: [
        "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', and '{t[6]}'.",
        "Summarize these topics: '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', and '{t[6]}'.",
        "What connects '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', and '{t[6]}'?"
    ],
    8: [
        "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', and '{t[7]}'.",
        "Summarize the following list: '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', and '{t[7]}'.",
        "What is the connection between '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', and '{t[7]}'?",
        "Provide a comprehensive overview of '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', and '{t[7]}'.",
        "How do '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', and '{t[7]}' relate to one another?",
        "Find information regarding '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', and '{t[7]}'."
    ],
    9: [
        "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', and '{t[8]}'.",
        "Summarize the following list: '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', and '{t[8]}'.",
        "What is the connection between '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', and '{t[8]}'?",
        "Provide a comprehensive overview of '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', and '{t[8]}'.",
        "How do '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', and '{t[8]}' relate to one another?",
        "Find information regarding '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', and '{t[8]}'."
    ],
    10: [
        "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', and '{t[9]}'.",
        "Summarize the following list: '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', and '{t[9]}'.",
        "What is the connection between '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', and '{t[9]}'?",
        "Provide a comprehensive overview of '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', and '{t[9]}'.",
        "How do '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', and '{t[9]}' relate to one another?",
        "Find information regarding '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', and '{t[9]}'."
    ],
    15: [
        "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', '{t[9]}', '{t[10]}', '{t[11]}', '{t[12]}', '{t[13]}', and '{t[14]}'.",
        "Summarize the following list: '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', '{t[9]}', '{t[10]}', '{t[11]}', '{t[12]}', '{t[13]}', and '{t[14]}'.",
        "What is the connection between '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', '{t[9]}', '{t[10]}', '{t[11]}', '{t[12]}', '{t[13]}', and '{t[14]}'?",
        "Provide a comprehensive overview of '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', '{t[9]}', '{t[10]}', '{t[11]}', '{t[12]}', '{t[13]}', and '{t[14]}'.",
        "How do '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', '{t[9]}', '{t[10]}', '{t[11]}', '{t[12]}', '{t[13]}', and '{t[14]}' relate to one another?",
        "Find information regarding '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', '{t[9]}', '{t[10]}', '{t[11]}', '{t[12]}', '{t[13]}', and '{t[14]}'."
    ],
    20: [
        "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', '{t[9]}', '{t[10]}', '{t[11]}', '{t[12]}', '{t[13]}', '{t[14]}', '{t[15]}', '{t[16]}', '{t[17]}', '{t[18]}', and '{t[19]}'.",
        "Summarize the following list: '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', '{t[9]}', '{t[10]}', '{t[11]}', '{t[12]}', '{t[13]}', '{t[14]}', '{t[15]}', '{t[16]}', '{t[17]}', '{t[18]}', and '{t[19]}'.",
        "What is the connection between '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', '{t[9]}', '{t[10]}', '{t[11]}', '{t[12]}', '{t[13]}', '{t[14]}', '{t[15]}', '{t[16]}', '{t[17]}', '{t[18]}', and '{t[19]}'?",
        "Provide a comprehensive overview of '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', '{t[9]}', '{t[10]}', '{t[11]}', '{t[12]}', '{t[13]}', '{t[14]}', '{t[15]}', '{t[16]}', '{t[17]}', '{t[18]}', and '{t[19]}'.",
        "How do '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', '{t[9]}', '{t[10]}', '{t[11]}', '{t[12]}', '{t[13]}', '{t[14]}', '{t[15]}', '{t[16]}', '{t[17]}', '{t[18]}', and '{t[19]}' relate to one another?",
        "Find information regarding '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', '{t[6]}', '{t[7]}', '{t[8]}', '{t[9]}', '{t[10]}', '{t[11]}', '{t[12]}', '{t[13]}', '{t[14]}', '{t[15]}', '{t[16]}', '{t[17]}', '{t[18]}', and '{t[19]}'."
    ]
}

# 실험할 N 값들
N_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20]

print(f"=== Incremental Query Experiment (Positive Only Pool Generation) ===")
print(f"Model: {MODEL_ID}")
print(f"Embedding File: {LOAD_FILE}")
print(f"Output Dir: {OUTPUT_DIR}")
print(f"================================================================")

# ==========================================
# 1. 저장된 데이터 및 모델 로드
# ==========================================
print("\n[1/5] Loading cached data...")
if not os.path.exists(LOAD_FILE):
    raise FileNotFoundError(f"Cached file not found at {LOAD_FILE}. Please run 'encode_corpus.py' first.")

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
    print("Warning: 'all_docs_roles' not found. Assuming all docs are 'positive'.")
    all_docs_roles = ["positive"] * len(all_docs_titles)

# Positive Indices 추출 (Global Indices)
positive_indices = [i for i, role in enumerate(all_docs_roles) if role == 'positive']
print(f" -> Found {len(positive_indices)} positive documents out of {len(all_docs_titles)}.")

if not positive_indices:
    raise ValueError("No positive documents found! Cannot proceed with positive-only experiment.")

# [CRITICAL] Positive Only Pool 구성
# 검색 대상을 Positive 문서들로만 한정
positive_global_indices = positive_indices # List of global indices
search_corpus_embeddings = corpus_embeddings[positive_global_indices] # Tensor slicing

# Local Index (in search pool) -> Global Index 매핑
# search_corpus_embeddings의 i번째 문서는 전체 데이터의 positive_global_indices[i]번째 문서임
pos_to_global_idx = {i: global_idx for i, global_idx in enumerate(positive_global_indices)}

print(f" -> Constructed Positive-Only Search Pool: {search_corpus_embeddings.shape}")

# Cluster -> Topic(Label) 매핑 생성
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

# 클러스터 유사도 행렬 계산 (필요 시)
if MIXING_STRATEGY == 'distant' and cluster_sim_matrix is None and all_docs_clusters is not None:
    print(" -> Calculating cluster similarity matrix...")
    valid_cluster_ids = sorted(list(cluster_to_indices.keys()))
    centroids = []
    temp_embs = corpus_embeddings.cpu() if torch.is_tensor(corpus_embeddings) and corpus_embeddings.is_cuda else corpus_embeddings
    
    for c_id in valid_cluster_ids:
        indices = cluster_to_indices[c_id]
        if not indices:
            centroid = torch.zeros(temp_embs.shape[1])
        else:
            c_emb = temp_embs[indices]
            centroid = torch.mean(c_emb, dim=0)
        centroids.append(centroid)
    
    centroids = torch.stack(centroids)
    centroids_norm = torch.nn.functional.normalize(centroids, p=2, dim=1)
    cluster_sim_matrix = torch.mm(centroids_norm, centroids_norm.T)

if torch.cuda.is_available():
    search_corpus_embeddings = search_corpus_embeddings.to("cuda")

print("\n[2/5] Loading model...")
if "llama-embed-nemotron-8b" in MODEL_ID:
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
        tokenizer_kwargs={"padding_side": "left"},
        trust_remote_code=True
    )

# ==========================================
# 2. Atomic Query Embeddings 계산
# ==========================================
print("\n[2.5/5] Pre-computing Atomic Query Embeddings for Relatedness Calculation...")
atomic_queries = [f"Tell me about '{t}'." for t in all_docs_titles]
# atomic embeddings도 BF16으로 나올 수 있음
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
    
    # dtype check
    if vecs.dtype != torch.float32 and vecs.dtype != torch.float16 and vecs.dtype != torch.bfloat16:
         # Fallback just in case
         vecs = vecs.float()

    sim_matrix = torch.mm(vecs, vecs.T)
    triu_indices = torch.triu_indices(len(indices), len(indices), offset=1)
    pairwise_sims = sim_matrix[triu_indices[0], triu_indices[1]]
    return pairwise_sims.mean().item()

# ==========================================
# 3. 쿼리 생성 (Positive 문서만 사용)
# ==========================================
print("\n[3/5] Generating Queries...")

def generate_n_tuple_queries(n, num_samples):
    queries = []
    
    if n == 1:
        for _ in range(num_samples):
            # global index from positive_indices
            doc_idx = random.choice(positive_indices)
            title = all_docs_titles[doc_idx]
            template = random.choice(TEMPLATES[1])
            query_text = template.format(t=[title])
            rel_score = 1.0 
            
            for q_type in ["intra_topic", "inter_topic", "inter_cluster"]:
                queries.append({
                    "gt_indices": [doc_idx],
                    "n": 1,
                    "type": q_type,
                    "query": query_text,
                    "relatedness": rel_score
                })
        return queries

    samples_per_type = num_samples // 3
    
    # 1. Intra-Topic
    for _ in range(samples_per_type):
        valid_labels = [l for l in label_to_indices if any(all_docs_roles[i] == 'positive' for i in label_to_indices[l])]
        if not valid_labels: break
        
        label = random.choice(valid_labels)
        indices = label_to_indices[label]
        pos_indices_in_topic = [i for i in indices if all_docs_roles[i] == 'positive']
        
        if len(pos_indices_in_topic) < n: continue
            
        selected_indices = random.sample(pos_indices_in_topic, n)
        titles = [all_docs_titles[i] for i in selected_indices]
        template = random.choice(TEMPLATES.get(n, TEMPLATES[2]))
        query_text = template.format(t=titles)
        rel_score = calculate_relatedness(selected_indices, atomic_query_embeddings)
        
        queries.append({
            "gt_indices": selected_indices,
            "n": n,
            "type": "intra_topic",
            "query": query_text,
            "relatedness": rel_score
        })

    # 2. Inter-Topic
    if all_docs_clusters is not None:
        valid_clusters = [c for c, lbls in cluster_to_labels.items() if len(lbls) >= n]
        for _ in range(samples_per_type):
            if not valid_clusters: break
            c_id = random.choice(valid_clusters)
            selected_labels = random.sample(cluster_to_labels[c_id], n)
            selected_indices = []
            valid_sample = True
            for lbl in selected_labels:
                pos_indices = [i for i in label_to_indices[lbl] if all_docs_roles[i] == 'positive']
                if not pos_indices: 
                    valid_sample = False
                    break
                doc_idx = random.choice(pos_indices)
                selected_indices.append(doc_idx)
            
            if not valid_sample: continue

            titles = [all_docs_titles[i] for i in selected_indices]
            template = random.choice(TEMPLATES.get(n, TEMPLATES[2]))
            query_text = template.format(t=titles)
            rel_score = calculate_relatedness(selected_indices, atomic_query_embeddings)
            
            queries.append({
                "gt_indices": selected_indices,
                "n": n,
                "type": "inter_topic",
                "query": query_text,
                "relatedness": rel_score
            })

    # 3. Inter-Cluster
    for _ in range(samples_per_type):
        if all_docs_clusters is not None and len(cluster_to_indices) >= n:
            if MIXING_STRATEGY == 'distant' and cluster_sim_matrix is not None:
                candidates = []
                all_cluster_ids = list(cluster_to_indices.keys())
                for _ in range(20):
                    cand_clusters = random.sample(all_cluster_ids, n)
                    sim_sum = 0
                    pair_count = 0
                    for c1, c2 in itertools.combinations(cand_clusters, 2):
                        if isinstance(c1, int) and isinstance(c2, int):
                             sim = cluster_sim_matrix[c1, c2].item()
                        else:
                             sim = 0
                        sim_sum += sim
                        pair_count += 1
                    avg_sim = sim_sum / pair_count if pair_count > 0 else 0
                    candidates.append((cand_clusters, avg_sim))
                
                candidates.sort(key=lambda x: x[1])
                selected_clusters = candidates[0][0]
            else:
                selected_clusters = random.sample(list(cluster_to_indices.keys()), n)

            selected_indices = []
            valid_sample = True
            for c_idx in selected_clusters:
                c_indices = cluster_to_indices[c_idx]
                pos_indices = [i for i in c_indices if all_docs_roles[i] == 'positive']
                
                if not pos_indices:
                    valid_sample = False
                    break
                    
                doc_idx = random.choice(pos_indices)
                selected_indices.append(doc_idx)
            
            if not valid_sample: continue

        else:
            if len(positive_indices) < n: continue
            selected_indices = random.sample(positive_indices, n)

        titles = [all_docs_titles[i] for i in selected_indices]
        template = random.choice(TEMPLATES.get(n, TEMPLATES[2]))
        query_text = template.format(t=titles)
        rel_score = calculate_relatedness(selected_indices, atomic_query_embeddings)
        
        queries.append({
            "gt_indices": selected_indices,
            "n": n,
            "type": "inter_cluster",
            "query": query_text,
            "relatedness": rel_score
        })
        
    return queries

all_query_data = []
for n in N_VALUES:
    print(f" -> Generating for N={n}...")
    q_data = generate_n_tuple_queries(n, NUM_SAMPLES_PER_N)
    all_query_data.extend(q_data)

# ==========================================
# 4. 검색 수행 (Positive Only Pool)
# ==========================================
print("\n[4/5] Retrieving (Positive Only Pool)...")
queries_text = [q['query'] for q in all_query_data]
query_embeddings = model.encode(
    queries_text, 
    prompt_name="query", 
    batch_size=BATCH_SIZE, 
    show_progress_bar=True, 
    convert_to_tensor=True
)

SIMILARITY_BATCH_SIZE = 500  
all_top_k_indices_local = [] # Local indices within search_corpus_embeddings

for start_idx in tqdm(range(0, len(query_embeddings), SIMILARITY_BATCH_SIZE), desc="Similarity Search"):
    end_idx = min(start_idx + SIMILARITY_BATCH_SIZE, len(query_embeddings))
    batch_queries = query_embeddings[start_idx:end_idx]
    
    # [FIX] Ensure dtype compatibility
    if batch_queries.dtype != search_corpus_embeddings.dtype:
        batch_queries = batch_queries.to(dtype=search_corpus_embeddings.dtype)
        
    batch_similarity = model.similarity(batch_queries, search_corpus_embeddings)
    _, batch_indices = torch.topk(batch_similarity, k=TOP_K)
    all_top_k_indices_local.append(batch_indices.cpu())
    del batch_similarity, batch_indices
    torch.cuda.empty_cache()

top_k_indices_local = torch.cat(all_top_k_indices_local, dim=0).numpy().tolist()

# Convert Local Indices to Global Indices
print(" -> Converting local indices to global indices...")
top_k_indices_global = []
for local_indices in top_k_indices_local:
    global_indices = [pos_to_global_idx[l_idx] for l_idx in local_indices]
    top_k_indices_global.append(global_indices)

# ==========================================
# 5. 결과 저장 및 분석
# ==========================================
print("\n[5/5] Analyzing & Plotting...")
final_results = []

for i, q_data in enumerate(all_query_data):
    retrieved_ids = top_k_indices_global[i]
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
x = N_VALUES[1:] 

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
    ax.text(n, intra_r20_slice[i] + 0.02, f"Rel:{intra_rel_slice[i]:.2f}", ha='center', va='bottom', fontsize=8, color='#1f77b4', fontweight='bold')
    ax.text(n, inter_topic_r20_slice[i] + 0.02, f"Rel:{inter_topic_rel_slice[i]:.2f}", ha='center', va='bottom', fontsize=8, color='#2ca02c', fontweight='bold')
    ax.text(n, inter_cluster_r20_slice[i] - 0.04, f"Rel:{inter_cluster_rel_slice[i]:.2f}", ha='center', va='top', fontsize=8, color='#d62728', fontweight='bold')

ax.set_xlabel('Number of Documents in Query (N)')
ax.set_ylabel('Strict Recall @ 20')
ax.set_title(f'Multi-Document Retrieval: Recall vs N (3-Level Granularity, Positive Only)\nModel: {MODEL_SHORT_NAME}')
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
