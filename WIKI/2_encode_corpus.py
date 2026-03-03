import torch
import json
import os
import argparse
from sentence_transformers import SentenceTransformer

# ==========================================
# 0. 설정
# ==========================================
# Argument Parsing
parser = argparse.ArgumentParser(description='Encode corpus with a specific model.')
parser.add_argument('--model_name', type=str, default="Qwen/Qwen3-Embedding-0.6B", 
                    help='Hugging Face Model ID or local path (e.g., "Qwen/Qwen3-Embedding-0.6B")')
parser.add_argument('--data_file', type=str, default=None, 
                    help='Path to input jsonl file. If not provided, defaults to "data/dbpedia_style_400topics_v9.jsonl"')
parser.add_argument('--data_version', type=str, default="v9_cherry", help='Data version string (e.g., v9, v9_cherry)')
args = parser.parse_args()

MODEL_NAME = args.model_name

MODEL_SHORT_NAME = MODEL_NAME.split("/")[-1]

DATA_VERSION = args.data_version

# 경로 설정
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOCAL_MODEL_PATH = os.path.join(MODELS_DIR, MODEL_SHORT_NAME)

# 로컬 모델 우선 사용, 없으면 HF ID 사용
if os.path.exists(LOCAL_MODEL_PATH):
    MODEL_ID = LOCAL_MODEL_PATH
    print(f"Using local model from: {MODEL_ID}")
else:
    MODEL_ID = MODEL_NAME
    print(f"Local model not found at {LOCAL_MODEL_PATH}, using HF ID: {MODEL_ID}")

# 데이터 파일 경로
# 테스트용: "WIKI/dbpedia_style_50topics_v2_small.jsonl"
# 전체용: "data/dbpedia_style_50topics_v2.jsonl"
if args.data_file:
    DATA_FILE_PATH = args.data_file
else:
    DATA_FILE_PATH = f"data/dbpedia_style_400topics_{DATA_VERSION}.jsonl"

# 저장 경로 (모델 이름 기반 캐시 디렉토리)
CACHE_DIR = f"embeddings_cache_{MODEL_SHORT_NAME}_{DATA_VERSION}"
os.makedirs(CACHE_DIR, exist_ok=True)

if "cherry" in DATA_VERSION:
    SAVE_FILE = os.path.join(CACHE_DIR, "corpus_embeddings_cherry.pt")
else:
    SAVE_FILE = os.path.join(CACHE_DIR, "corpus_embeddings.pt")

BATCH_SIZE = 8

print(f"=== Corpus Encoding Settings ===")
print(f"Model: {MODEL_ID}")
print(f"Data File: {DATA_FILE_PATH}")
print(f"Save Path: {SAVE_FILE}")
print(f"================================")

# ==========================================
# 1. 데이터셋 로드 및 전처리
# ==========================================
print(f"\n[1/3] Loading Dataset...")

all_docs_text = []
all_docs_titles = []
all_docs_topic_ids = []
all_docs_urls = []
all_docs_roles = [] # [추가] Role (positive/hard_negative)
raw_labels = []
raw_clusters = []

if not os.path.exists(DATA_FILE_PATH):
    raise FileNotFoundError(f"File not found: {DATA_FILE_PATH}")

with open(DATA_FILE_PATH, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if not line.strip():
            continue
        try:
            item = json.loads(line, strict=False)
        except json.JSONDecodeError as e:
            print(f"Warning: Skipping line {i+1} due to JSON error: {e}")
            continue
        
        title = item.get('title', '').strip()
        content = item.get('content', '').strip()
        topic_name = item.get('topic_name', 'Unknown').strip()
        cluster_name = item.get('cluster_name', 'Unknown').strip()
        topic_id = item.get('topic_id', -1)
        url = item.get('url', '').strip()
        role = item.get('role', 'positive') # [추가] Role 정보 (없으면 기본값 positive)
        
        if len(content) < 10:
            continue
            
        all_docs_titles.append(title)
        all_docs_text.append(content)
        all_docs_topic_ids.append(topic_id)
        all_docs_urls.append(url)
        all_docs_roles.append(role) # [추가]
        raw_labels.append(topic_name)
        raw_clusters.append(cluster_name)

print(f" -> Loaded {len(all_docs_text)} documents.")

# 라벨 처리
unique_labels = sorted(list(set(raw_labels)))
label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
id_to_label = {idx: label for label, idx in label_to_id.items()}
NUM_LABELS = len(unique_labels)

all_docs_labels = [label_to_id[l] for l in raw_labels]

# 라벨별 문서 인덱스 그룹화 (쿼리 생성 시 필요)
label_to_indices = {i: [] for i in range(NUM_LABELS)}
for idx, label_id in enumerate(all_docs_labels):
    label_to_indices[label_id].append(idx)

print(f" -> Found {NUM_LABELS} unique topics.")

# 클러스터 처리
unique_clusters = sorted(list(set(raw_clusters)))
cluster_to_id = {cluster: idx for idx, cluster in enumerate(unique_clusters)}
id_to_cluster = {idx: cluster for cluster, idx in cluster_to_id.items()}
NUM_CLUSTERS = len(unique_clusters)

all_docs_clusters = [cluster_to_id[c] for c in raw_clusters]

cluster_to_indices = {i: [] for i in range(NUM_CLUSTERS)}
for idx, cluster_id in enumerate(all_docs_clusters):
    cluster_to_indices[cluster_id].append(idx)

print(f" -> Found {NUM_CLUSTERS} unique clusters.")

# ==========================================
# 2. 모델 로드
# ==========================================
print(f"\n[2/3] Loading model: {MODEL_ID}...")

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
        trust_remote_code=True,
        model_kwargs={'torch_dtype': torch.bfloat16}
    )

# ==========================================
# 3. Corpus 인코딩 및 저장
# ==========================================
print(f"\n[3/3] Encoding Corpus ({len(all_docs_text)} docs)...")
corpus_embeddings = model.encode(
    all_docs_text, 
    batch_size=BATCH_SIZE, 
    show_progress_bar=True, 
    convert_to_tensor=True
)

# NaN 값 검사
if torch.isnan(corpus_embeddings).any():
    print("⚠️ Warning: NaN values detected in corpus embeddings! Switching to float32 might fix this.")
    nan_count = torch.isnan(corpus_embeddings).sum().item()
    print(f" -> Found {nan_count} NaN values.")
    # NaN을 0으로 대체하거나 처리가 필요할 수 있음
    corpus_embeddings = torch.nan_to_num(corpus_embeddings, nan=0.0)

# ==========================================
# 4. 클러스터 Centroid 및 거리 계산
# ==========================================
print(f"\n[4/4] Calculating Cluster Centroids & Similarity Matrix...")

cluster_centroids = []
valid_cluster_ids = sorted(list(cluster_to_indices.keys()))

# 1. Centroid 계산
for c_id in valid_cluster_ids:
    indices = cluster_to_indices[c_id]
    if not indices:
        # 비어있는 클러스터 처리 (0벡터)
        centroid = torch.zeros(corpus_embeddings.shape[1], dtype=corpus_embeddings.dtype)
    else:
        # 해당 클러스터 문서들의 평균
        c_emb = corpus_embeddings[indices]
        centroid = torch.mean(c_emb, dim=0)
    cluster_centroids.append(centroid)

cluster_centroids = torch.stack(cluster_centroids) # Shape: [Num_Clusters, Emb_Dim]

# 2. Similarity Matrix 계산 (Cosine Similarity)
# 정규화
centroids_norm = torch.nn.functional.normalize(cluster_centroids, p=2, dim=1)
# 내적 (Similarity Matrix) -> Shape: [Num_Clusters, Num_Clusters]
cluster_sim_matrix = torch.mm(centroids_norm, centroids_norm.T)

print(f" -> Calculated centroids for {len(cluster_centroids)} clusters.")
print(f" -> Similarity Matrix Shape: {cluster_sim_matrix.shape}")

save_data = {
    "corpus_embeddings": corpus_embeddings,
    "all_docs_titles": all_docs_titles,
    "all_docs_text": all_docs_text,  # [변경] Content 저장
    "all_docs_topic_ids": all_docs_topic_ids, # [추가] Topic ID
    "all_docs_urls": all_docs_urls, # [추가] URL
    "all_docs_roles": all_docs_roles, # [추가] Role 정보
    "all_docs_labels": all_docs_labels,
    "label_to_indices": label_to_indices,
    "label_to_id": label_to_id,
    "id_to_label": id_to_label,
    "unique_labels": unique_labels,
    "all_docs_clusters": all_docs_clusters,
    "cluster_to_indices": cluster_to_indices,
    "cluster_to_id": cluster_to_id,
    "id_to_cluster": id_to_cluster,
    "unique_clusters": unique_clusters,
    "cluster_centroids": cluster_centroids,       # [추가]
    "cluster_sim_matrix": cluster_sim_matrix,     # [추가]
    "model_id": MODEL_ID
}

torch.save(save_data, SAVE_FILE)
print(f"\n✅ Corpus embeddings and metadata saved to '{SAVE_FILE}'")
print(f"Now you can run 'run_query_experiment.py' repeatedly without re-encoding documents.")


