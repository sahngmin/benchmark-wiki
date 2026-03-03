import json
import torch
import os
import re
import numpy as np
import matplotlib.pyplot as plt
import argparse
from tqdm import tqdm
from collections import defaultdict
from sentence_transformers import SentenceTransformer

def clean_title_for_matching(title):
    """
    제목에서 괄호 부분 제거 및 앞뒤 공백 제거.
    예: "Apollo (mythology)" -> "Apollo"
    """
    return re.sub(r'\s*\(.*?\)', '', title).strip()

def smart_replace(text, source, target):
    """
    Source 문자열의 대소문자 패턴을 유지하면서 Target 문자열로 치환.
    - Title Case: "Machine Learning" -> "Deep Learning"
    - Lower Case: "machine learning" -> "deep learning"
    - Upper Case: "MACHINE LEARNING" -> "DEEP LEARNING"
    - Whitespace robust: "Machine   Learning" or "Machine\nLearning" matches "Machine Learning"
    """
    # 공백을 유연하게 매칭하기 위해 split 후 \s+로 연결
    parts = source.split()
    if not parts: return text, 0
    
    escaped_parts = [re.escape(p) for p in parts]
    pattern_str = r'\s+'.join(escaped_parts)
    
    # 단어 경계(\b)를 추가하여 부분 매칭 방지 (선택 사항이나 정확도를 위해 권장)
    # 하지만 특수문자로 시작/끝나는 제목도 있으므로 주의 필요.
    # 여기서는 안전하게 그냥 매칭하되, 길이가 긴 순서대로 매칭하는 전략이 필요할 수 있음.
    # 일단은 단순 매칭 사용.
    
    pattern = re.compile(pattern_str, re.IGNORECASE)
    
    def replace_callback(match):
        matched_text = match.group(0)
        
        # 1. 모두 소문자인 경우
        if matched_text.islower():
            return target.lower()
        # 2. 모두 대문자인 경우
        elif matched_text.isupper():
            return target.upper()
        # 3. Title Case (첫 글자 대문자)인 경우
        elif matched_text[0].isupper():
            # Target도 첫 글자만 대문자로 변환 (나머지는 유지)
            return target[0].upper() + target[1:]
        # 그 외 (혼합된 경우 등) -> 그냥 Target 원본 사용
        else:
            return target

    new_text, count = pattern.subn(replace_callback, text)
    return new_text, count

# ==========================================
# 0. 설정
# ==========================================
# Argument Parsing
parser = argparse.ArgumentParser(description='Run cherry picking with a specific model.')
parser.add_argument('--model_name', type=str, default="Qwen/Qwen3-Embedding-0.6B", 
                    help='Hugging Face Model ID or local path (e.g., "Qwen/Qwen3-Embedding-0.6B")')
parser.add_argument('--data_version', type=str, default="v9", help='Data version string (e.g., v9)')
args = parser.parse_args()

MODEL_NAME = args.model_name
DATA_VERSION = args.data_version

MODEL_SHORT_NAME = MODEL_NAME.split("/")[-1]

# 경로 설정
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOCAL_MODEL_PATH = os.path.join(MODELS_DIR, MODEL_SHORT_NAME)

# 로컬 모델 우선 사용
if os.path.exists(LOCAL_MODEL_PATH):
    MODEL_ID = LOCAL_MODEL_PATH
else:
    MODEL_ID = MODEL_NAME

# 파일 경로
CACHE_DIR = f"embeddings_cache_{MODEL_SHORT_NAME}_{DATA_VERSION}"
INPUT_EMBEDDING_FILE = os.path.join(CACHE_DIR, "corpus_embeddings.pt")
OUTPUT_EMBEDDING_FILE = os.path.join(CACHE_DIR, "corpus_embeddings_cherry_promptwithcluster.pt")
OUTPUT_EMBEDDING_POSITIVE_FILE = os.path.join(CACHE_DIR, "corpus_embeddings_cherry_promptwithcluster_positive_only.pt")
STATS_PLOT_FILE = os.path.join(CACHE_DIR, "cherry_pick_prompt_stats.png")

# 필터링 설정 (Adaptive)
# MAX_DOCS_PER_TOPIC = 200     
# DROP_BOTTOM_PERCENTILE = 75  # Top 50% 유지 (나머지 제거)
# TARGET_COUNT = int(MAX_DOCS_PER_TOPIC * (1 - DROP_BOTTOM_PERCENTILE / 100))

# [변경] Positive(Query 대상)와 Hard Negative(검색 대상이지만 Query 생성 안 함) 구분
PERCENTILE_POSITIVE = 25       # 상위 25% -> Positive (Query Generation Source)
PERCENTILE_HARD_NEGATIVE = 50  # 상위 25%~50% -> Hard Negative (Distractors)
# 나머지 50% -> Removed

# 기준 템플릿 (앙상블)
# 단일 프롬프트보다 여러 관점의 프롬프트를 평균내어 사용하는 것이 더 강건함 (Robust Reference)
PROMPT_TEMPLATES = [
    "A document about {topic}.",
    "A Wikipedia article describing {topic}.",
    "The definition and overview of {topic}.",
    "Detailed information regarding {topic}.",
    "Key concepts and facts about {topic}."
]

# 클러스터 매핑 파일 로드
CLUSTER_MAPPING_FILE = os.path.join(BASE_DIR, "WIKI", "data", "topic_cluster_mapping.json")
cluster_mapping = {}
if os.path.exists(CLUSTER_MAPPING_FILE):
    with open(CLUSTER_MAPPING_FILE, "r", encoding="utf-8") as f:
        cluster_mapping = json.load(f)
    print(f"Loaded cluster mapping for {len(cluster_mapping)} clusters.")
else:
    print("Warning: Cluster mapping file not found. Using default prompts.")

# 고도화된 프롬프트 템플릿 (Cluster Context 포함)
PROMPT_TEMPLATES_WITH_CLUSTER = [
    "A document about {topic} in the context of {cluster}.",
    "A Wikipedia article describing {topic} related to {cluster}.",
    "The definition and overview of {topic} within the field of {cluster}.",
    "Detailed information regarding {topic} ({cluster}).",
    "Key concepts and facts about {topic} in {cluster}."
]

print(f"=== Cherry Picking (Prompt-based, Adaptive) ===")
print(f"Goal: Select Positive (Top {PERCENTILE_POSITIVE}%) and Hard Negative (Top {PERCENTILE_POSITIVE}%-{PERCENTILE_HARD_NEGATIVE}%)")
print(f"Input: {INPUT_EMBEDDING_FILE}")
print(f"Output: {OUTPUT_EMBEDDING_FILE}")
print(f"===============================================")

# ==========================================
# 2. 데이터 및 모델 로드
# ==========================================
if not os.path.exists(INPUT_EMBEDDING_FILE):
    raise FileNotFoundError("Embedding cache not found.")

print(f"Loading data from {INPUT_EMBEDDING_FILE}...")
data = torch.load(INPUT_EMBEDDING_FILE)
corpus_embeddings = data["corpus_embeddings"]

# 입력 데이터 NaN 체크
if torch.isnan(corpus_embeddings).any():
    print("⚠️ Warning: Input corpus embeddings contain NaN values! Attempting to fix...")
    corpus_embeddings = torch.nan_to_num(corpus_embeddings, nan=0.0)

all_docs_titles = data["all_docs_titles"]
label_to_indices = data["label_to_indices"]
id_to_label = data.get("id_to_label", {})
unique_labels = data.get("unique_labels", [])
all_docs_clusters = data.get("all_docs_clusters", [])

if torch.cuda.is_available():
    corpus_embeddings = corpus_embeddings.to("cuda")

print(f"Loading model for prompt encoding: {MODEL_ID}...")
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
# 3. Prompt 기준 유사도 계산 및 필터링
# ==========================================
print("\nCalculating prompt similarities...")

remove_indices_set = set()
topic_stats = {} 
doc_roles = {} # [추가] Global Index -> Role ("positive", "hard_negative")
global_replace_stats = {} # [추가] Global Index -> Replace Count
global_target_titles = {} # [추가] Global Index -> Target Title (Hard Negative Only)
all_sims_distribution = []

for label, indices in tqdm(label_to_indices.items(), desc="Processing Topics"):
    if len(indices) == 0: continue
    
    # 1. 해당 토픽의 문서 임베딩 가져오기
    idx_tensor = torch.tensor(indices, device=corpus_embeddings.device)
    topic_doc_embs = torch.index_select(corpus_embeddings, 0, idx_tensor) # [N_docs, Dim]
    
    # 2. Reference Embedding 생성 (Prompt Encoding - Ensemble)
    topic_name = id_to_label.get(label, "Unknown Topic")
    
    # 해당 토픽의 클러스터 정보 찾기
    # label_to_indices[label]의 첫 번째 문서의 클러스터 ID를 사용
    first_doc_idx = indices[0]
    cluster_id = all_docs_clusters[first_doc_idx] if all_docs_clusters else -1
    cluster_key = f"Cluster_{cluster_id}"
    cluster_name = cluster_mapping.get(cluster_key, "").replace("_", " ")
    print(cluster_name)
    prompt_embs = []
    with torch.no_grad():
        # 클러스터 정보가 있으면 고도화된 프롬프트 사용, 없으면 기존 프롬프트 사용
        if cluster_name:
            templates = PROMPT_TEMPLATES_WITH_CLUSTER
            format_kwargs = {"topic": topic_name, "cluster": cluster_name}
        else:
            templates = PROMPT_TEMPLATES
            format_kwargs = {"topic": topic_name}
            
        for template in templates:
            prompt_text = template.format(**format_kwargs)
            emb = model.encode(prompt_text, convert_to_tensor=True, show_progress_bar=False)
            if torch.isnan(emb).any():
                 emb = torch.nan_to_num(emb, nan=0.0)
            prompt_embs.append(emb)
    
    # 여러 프롬프트 임베딩의 평균을 기준점으로 사용
    # shape: [N_prompts, Dim] -> [1, Dim]
    prompt_embs_stack = torch.stack(prompt_embs)
    ref_emb = torch.mean(prompt_embs_stack, dim=0, keepdim=True)
            
    # 3. 유사도 계산 (Cosine Similarity)
    # 정규화
    docs_norm = torch.nn.functional.normalize(topic_doc_embs, p=2, dim=1)
    ref_norm = torch.nn.functional.normalize(ref_emb, p=2, dim=1)
    
    # Dot Product -> [N_docs, 1]
    sims = torch.mm(docs_norm, ref_norm.T).squeeze()
    
    if sims.ndim == 0: # 문서가 1개인 경우 scalar가 됨
        sims = sims.unsqueeze(0)
        
    # BFloat16 -> Float32 변환 후 Numpy 변환
    sims_np = sims.detach().float().cpu().numpy()
    all_sims_distribution.extend(sims_np)
    
    # 4. 필터링 및 역할 할당 (Positive vs Hard Negative)
    current_count = len(indices)
    
    # 내림차순 정렬 (유사도 높은 순)
    sorted_indices_local = np.argsort(sims_np)[::-1]
    
    # 컷오프 계산
    limit_pos = int(current_count * (PERCENTILE_POSITIVE / 100.0))
    limit_neg = int(current_count * (PERCENTILE_HARD_NEGATIVE / 100.0))
    
    # 최소 1개 보장 로직 (데이터가 너무 적을 경우)
    if limit_pos < 1 and current_count > 0:
        limit_pos = 1
    if limit_neg < limit_pos and current_count > limit_pos:
        limit_neg = limit_pos + 1
        
    # 인덱스 분류
    # 1) Positive: 0 ~ limit_pos
    local_pos_indices = sorted_indices_local[:limit_pos]
    
    # 2) Hard Negative: limit_pos ~ limit_neg
    local_neg_indices = sorted_indices_local[limit_pos:limit_neg]
    
    # 3) Removed: limit_neg ~ End
    local_removed_indices = sorted_indices_local[limit_neg:]
    
    # Global Index 매핑 및 Role 저장
    # (여기서는 임시로 리스트에 담아두고 나중에 재구성)
    for l_idx in local_removed_indices:
        original_idx = indices[l_idx]
        remove_indices_set.add(original_idx)
        
    topic_stats[topic_name] = {
        'mean': np.mean(sims_np),
        'removed': len(local_removed_indices),
        'positive': len(local_pos_indices),
        'hard_negative': len(local_neg_indices),
        'total': current_count
        # 'replaced_docs': ... (집계 복잡하므로 생략하거나 별도 계산 필요)
    }
    
    # 역할 정보를 저장하기 위해 임시 딕셔너리에 저장 (Global Index -> Role)
    # 루프 밖에서 초기화 필요: doc_roles = {}
    for l_idx in local_pos_indices:
        doc_roles[indices[l_idx]] = "positive"
    for l_idx in local_neg_indices:
        doc_roles[indices[l_idx]] = "hard_negative"

    # [NEW] Hard Negative Enhancement
    # Hard Negative 문서의 본문에서 자기 자신의 Title을 같은 토픽 내 Positive Title로 치환
    
    # replace_stats 변수는 루프 밖에서 초기화해야 누적됨
    # 하지만 현재 구조상 루프 내에서 topic별로 처리하므로, 여기서는 해당 topic에 대한 stat만 갱신하거나 global 변수를 써야 함.
    # 그러나 'new_all_docs_replace_counts'를 생성할 때 인덱스 매핑이 필요하므로,
    # global dictionary 'global_replace_stats'를 사용하는 것이 안전함.
    
    if len(local_pos_indices) > 0 and "all_docs_text" in data:
        for l_idx in local_neg_indices:
            neg_idx = indices[l_idx]
            
            # 소스 정보
            source_title = all_docs_titles[neg_idx]
            source_text = data["all_docs_text"][neg_idx]
            
            # 타겟 정보 (Positive 중 랜덤 선택)
            target_l_idx = np.random.choice(local_pos_indices)
            target_idx = indices[target_l_idx]
            target_title = all_docs_titles[target_idx]
            
            # 치환 (Smart Replace 적용)
            # 1차 시도: 원본 Title 그대로
            new_text, count = smart_replace(source_text, source_title, target_title)
            
            # 2차 시도: 괄호 제거한 Clean Title (1차에서 실패했거나, 추가적인 매칭을 위해)
            # 단, Clean Title이 너무 짧으면 오매칭 위험이 있으므로 길이 체크 (예: 2글자 이상)
            clean_source = clean_title_for_matching(source_title)
            if clean_source != source_title and len(clean_source) >= 2:
                # 이미 1차에서 바뀐 new_text에 대해 추가 치환 시도
                new_text_2, count_2 = smart_replace(new_text, clean_source, target_title)
                new_text = new_text_2
                count += count_2
            
            # 치환이 실제로 일어난 경우에만 업데이트
            if count > 0:
                # 데이터 업데이트 (메모리 상의 원본 데이터 수정)
                data["all_docs_text"][neg_idx] = new_text
                
                # 글로벌 스탯에 저장 (나중에 리스트 생성용)
                global_replace_stats[neg_idx] = count
                global_target_titles[neg_idx] = target_title # [추가] 어떤 타이틀로 바꿨는지 기록
                
                # 임베딩 재계산 및 업데이트
                with torch.no_grad():
                    new_emb = model.encode(new_text, convert_to_tensor=True, show_progress_bar=False)
                    corpus_embeddings[neg_idx] = new_emb.to(corpus_embeddings.device)

print(f"\n[Analysis Complete]")
print(f" -> Total Docs: {len(all_docs_titles)}")
print(f" -> Docs to Remove: {len(remove_indices_set)} ({len(remove_indices_set)/len(all_docs_titles)*100:.2f}%)")

# ==========================================
# 4. 임베딩 파일 재구성
# ==========================================
print("\nReconstructing embedding data structure...")

old_to_new_idx = {}
new_idx_counter = 0
valid_indices = []

# For positive only
old_to_new_idx_pos = {}
new_idx_counter_pos = 0
valid_indices_pos = []

for old_idx in range(len(all_docs_titles)):
    if old_idx not in remove_indices_set:
        old_to_new_idx[old_idx] = new_idx_counter
        valid_indices.append(old_idx)
        new_idx_counter += 1

        # Positive Only
        if doc_roles.get(old_idx) == "positive":
            old_to_new_idx_pos[old_idx] = new_idx_counter_pos
            valid_indices_pos.append(old_idx)
            new_idx_counter_pos += 1

# Tensor Slicing
valid_indices_tensor = torch.tensor(valid_indices, device=corpus_embeddings.device)
new_corpus_embeddings = torch.index_select(corpus_embeddings, 0, valid_indices_tensor)

# List Slicing
new_all_docs_titles = [all_docs_titles[i] for i in valid_indices]
new_all_docs_clusters = [all_docs_clusters[i] for i in valid_indices] if all_docs_clusters else []
# [추가] Role 정보 리스트 생성 (순서 보장)
new_all_docs_roles = [doc_roles.get(i, "positive") for i in valid_indices] # Default to positive if missing (shouldn't happen)
# [추가] 치환 횟수 정보 저장 (리스트 형태, 없으면 0)
new_all_docs_replace_counts = [global_replace_stats.get(i, 0) for i in valid_indices]
# [추가] 타겟 타이틀 정보 저장 (리스트 형태, 없으면 None)
new_all_docs_target_titles = [global_target_titles.get(i, None) for i in valid_indices]

# Label Map Rebuilding
new_label_to_indices = defaultdict(list)
for old_label, old_idx_list in label_to_indices.items():
    new_list = []
    for old_idx in old_idx_list:
        if old_idx in old_to_new_idx:
            new_list.append(old_to_new_idx[old_idx])
    if new_list:
        new_label_to_indices[old_label] = new_list

# Cluster Map Rebuilding
new_cluster_to_indices = defaultdict(list)
if "cluster_to_indices" in data:
    for old_c_id, old_idx_list in data["cluster_to_indices"].items():
        new_list = []
        for old_idx in old_idx_list:
            if old_idx in old_to_new_idx:
                new_list.append(old_to_new_idx[old_idx])
        if new_list:
            new_cluster_to_indices[old_c_id] = new_list

cherry_data = {
    "corpus_embeddings": new_corpus_embeddings,
    "all_docs_titles": new_all_docs_titles,
    "all_docs_roles": new_all_docs_roles, # [추가] Role 정보 저장
    "all_docs_replace_counts": new_all_docs_replace_counts, # [추가] 치환 횟수 저장
    "all_docs_target_titles": new_all_docs_target_titles, # [추가] 타겟 타이틀 저장
    "label_to_indices": dict(new_label_to_indices),
    "id_to_label": id_to_label,
    "unique_labels": unique_labels,
    "all_docs_clusters": new_all_docs_clusters,
    "unique_clusters": data.get("unique_clusters", []),
    "id_to_cluster": data.get("id_to_cluster", {}),
    "cluster_to_indices": dict(new_cluster_to_indices),
    "cluster_centroids": data.get("cluster_centroids", None),
    "cluster_sim_matrix": data.get("cluster_sim_matrix", None),
    "all_docs_text": [data["all_docs_text"][i] for i in valid_indices] if "all_docs_text" in data else [],
    "all_docs_topic_ids": [data["all_docs_topic_ids"][i] for i in valid_indices] if "all_docs_topic_ids" in data else [],
    "all_docs_urls": [data["all_docs_urls"][i] for i in valid_indices] if "all_docs_urls" in data else []
}

print(f" -> New Shape: {new_corpus_embeddings.shape}")
print(f"Saving to {OUTPUT_EMBEDDING_FILE}...")
torch.save(cherry_data, OUTPUT_EMBEDDING_FILE)

# ==========================================
# 4-0. Positive Only 데이터 구성 및 저장
# ==========================================
print("\nConstructing Positive-Only embedding data structure...")

# Tensor Slicing
if len(valid_indices_pos) > 0:
    valid_indices_pos_tensor = torch.tensor(valid_indices_pos, device=corpus_embeddings.device)
    new_corpus_embeddings_pos = torch.index_select(corpus_embeddings, 0, valid_indices_pos_tensor)

    # List Slicing
    new_all_docs_titles_pos = [all_docs_titles[i] for i in valid_indices_pos]
    new_all_docs_clusters_pos = [all_docs_clusters[i] for i in valid_indices_pos] if all_docs_clusters else []
    new_all_docs_roles_pos = [doc_roles.get(i, "positive") for i in valid_indices_pos]
    new_all_docs_replace_counts_pos = [global_replace_stats.get(i, 0) for i in valid_indices_pos]
    new_all_docs_target_titles_pos = [global_target_titles.get(i, None) for i in valid_indices_pos]

    # Label Map Rebuilding
    new_label_to_indices_pos = defaultdict(list)
    for old_label, old_idx_list in label_to_indices.items():
        new_list = []
        for old_idx in old_idx_list:
            if old_idx in old_to_new_idx_pos:
                new_list.append(old_to_new_idx_pos[old_idx])
        if new_list:
            new_label_to_indices_pos[old_label] = new_list

    # Cluster Map Rebuilding
    new_cluster_to_indices_pos = defaultdict(list)
    if "cluster_to_indices" in data:
        for old_c_id, old_idx_list in data["cluster_to_indices"].items():
            new_list = []
            for old_idx in old_idx_list:
                if old_idx in old_to_new_idx_pos:
                    new_list.append(old_to_new_idx_pos[old_idx])
            if new_list:
                new_cluster_to_indices_pos[old_c_id] = new_list

    cherry_data_pos = {
        "corpus_embeddings": new_corpus_embeddings_pos,
        "all_docs_titles": new_all_docs_titles_pos,
        "all_docs_roles": new_all_docs_roles_pos,
        "all_docs_replace_counts": new_all_docs_replace_counts_pos,
        "all_docs_target_titles": new_all_docs_target_titles_pos,
        "label_to_indices": dict(new_label_to_indices_pos),
        "id_to_label": id_to_label,
        "unique_labels": unique_labels,
        "all_docs_clusters": new_all_docs_clusters_pos,
        "unique_clusters": data.get("unique_clusters", []),
        "id_to_cluster": data.get("id_to_cluster", {}),
        "cluster_to_indices": dict(new_cluster_to_indices_pos),
        "cluster_centroids": data.get("cluster_centroids", None),
        "cluster_sim_matrix": data.get("cluster_sim_matrix", None),
        "all_docs_text": [data["all_docs_text"][i] for i in valid_indices_pos] if "all_docs_text" in data else [],
        "all_docs_topic_ids": [data["all_docs_topic_ids"][i] for i in valid_indices_pos] if "all_docs_topic_ids" in data else [],
        "all_docs_urls": [data["all_docs_urls"][i] for i in valid_indices_pos] if "all_docs_urls" in data else []
    }

    print(f" -> Positive Only Shape: {new_corpus_embeddings_pos.shape}")
    print(f"Saving to {OUTPUT_EMBEDDING_POSITIVE_FILE}...")
    torch.save(cherry_data_pos, OUTPUT_EMBEDDING_POSITIVE_FILE)
else:
    print("Warning: No positive indices found. Skipping positive-only save.")

# ==========================================
# 4-1. JSONL 파일 복원 (Cherry-Picked)
# ==========================================
# 저장 경로 설정: WIKI/data/dbpedia_style_400topics_{DATA_VERSION}_cherry.jsonl
OUTPUT_JSONL_FILE = os.path.join(BASE_DIR, "WIKI", "data", f"dbpedia_style_400topics_{DATA_VERSION}_cherry.jsonl")

print(f"\nSaving filtered data to JSONL: {OUTPUT_JSONL_FILE}...")

if "all_docs_text" in data:
    new_all_docs_text = cherry_data["all_docs_text"]
    new_all_docs_topic_ids = cherry_data["all_docs_topic_ids"]
    new_all_docs_urls = cherry_data["all_docs_urls"]
    new_all_docs_roles = cherry_data["all_docs_roles"] # [추가]
    new_all_docs_replace_counts = cherry_data["all_docs_replace_counts"] # [추가]
    new_all_docs_target_titles = cherry_data["all_docs_target_titles"] # [추가]
    
    # id_to_label, id_to_cluster 역매핑
    # new_label_to_indices는 {label_id: [new_idx, ...]}
    # 이를 역으로 {new_idx: label_id}로 매핑
    new_idx_to_label_id = {}
    for l_id, idxs in new_label_to_indices.items():
        for idx in idxs:
            new_idx_to_label_id[idx] = l_id
            
    new_idx_to_cluster_id = {}
    if "cluster_to_indices" in cherry_data:
        for c_id, idxs in cherry_data["cluster_to_indices"].items():
            for idx in idxs:
                new_idx_to_cluster_id[idx] = c_id
    
    import json
    with open(OUTPUT_JSONL_FILE, "w", encoding="utf-8") as f:
        for i, title in enumerate(new_all_docs_titles):
            # 메타데이터 복원
            label_id = new_idx_to_label_id.get(i)
            cluster_id = new_idx_to_cluster_id.get(i)
            
            topic_name = id_to_label.get(label_id, "Unknown")
            cluster_name = cherry_data["id_to_cluster"].get(cluster_id, "Unknown")
            
            item = {
                "topic_id": new_all_docs_topic_ids[i] if new_all_docs_topic_ids else -1,
                "cluster_name": cluster_name,
                "topic_name": topic_name,
                "title": title,
                "role": new_all_docs_roles[i], # [추가] positive / hard_negative
                "replace_count": new_all_docs_replace_counts[i], # [추가] 치환 횟수
                "target_title": new_all_docs_target_titles[i], # [추가] 치환된 타겟 타이틀
                "content": new_all_docs_text[i],
                "url": new_all_docs_urls[i] if new_all_docs_urls else ""
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    print(f"🎉 Cherry-picked JSONL saved! ({len(new_all_docs_titles)} docs)")
else:
    print("Warning: 'all_docs_text' not found in embeddings file. Cannot reconstruct JSONL.")



# ==========================================
# 5. 시각화
# ==========================================
plt.figure(figsize=(12, 6))

# Subplot 1: Similarity Distribution
plt.subplot(1, 2, 1)

# NaN/Inf 값 필터링
all_sims_np = np.array(all_sims_distribution)
valid_sims = all_sims_np[np.isfinite(all_sims_np)]

if len(valid_sims) > 0:
    plt.hist(valid_sims, bins=50, color='lightgreen', edgecolor='black')
    print(f" -> Histogram drawn with {len(valid_sims)} valid similarity scores.")
else:
    plt.text(0.5, 0.5, "No valid data (All NaN/Inf)", ha='center', va='center', fontsize=12)
    print("Warning: All similarity scores are NaN or Inf. Skipping histogram.")

plt.title(f"Doc-to-Prompt Similarity\n(Ensemble of {len(PROMPT_TEMPLATES)} Prompts)")
plt.xlabel('Cosine Similarity')
plt.ylabel('Count')

# Subplot 2: Removal Counts
plt.subplot(1, 2, 2)
sorted_stats = sorted(topic_stats.items(), key=lambda x: x[1]['removed'], reverse=True)[:15]
names = [k[:10]+".." for k, v in sorted_stats]
counts = [v['removed'] for k, v in sorted_stats]
plt.bar(names, counts, color='salmon')
plt.title(f'Top 15 Topics by Removed Count')
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig(STATS_PLOT_FILE)
print(f"🎉 Done! Stats plot saved to {STATS_PLOT_FILE}")

