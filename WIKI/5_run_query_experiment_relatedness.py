import torch
import json
import random
import itertools
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util

matplotlib.use('Agg')

# ==========================================
# 0. 설정
# ==========================================
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
# MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
# MODEL_NAME = "google/embeddinggemma-300m"

MODEL_SHORT_NAME = MODEL_NAME.split("/")[-1]
DATA_VERSION = "v8"

# 경로 설정
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOCAL_MODEL_PATH = os.path.join(MODELS_DIR, MODEL_SHORT_NAME)

if os.path.exists(LOCAL_MODEL_PATH):
    MODEL_ID = LOCAL_MODEL_PATH
else:
    MODEL_ID = MODEL_NAME

CACHE_DIR = f"embeddings_cache_{MODEL_SHORT_NAME}_{DATA_VERSION}"
LOAD_FILE = os.path.join(CACHE_DIR, "corpus_embeddings_cherry_promptwithcluster.pt")

# 결과 저장 경로
OUTPUT_DIR = f"results_experiments_{MODEL_SHORT_NAME}_{DATA_VERSION}_relatedness_metric"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "relatedness_experiment_results.json")

# 하이퍼파라미터
BATCH_SIZE = 32
TOP_K = 30
SAMPLES_PER_BIN = 500  # 각 Relatedness 구간(Bin) 당 목표 샘플 수
NUM_BINS = 5           # 구간 개수
POOL_SIZE_MULTIPLIER = 20 # 목표 샘플 수 대비 몇 배의 후보군을 만들 것인가 (분포 확보용)

# N값 범위 (2~7)
N_VALUES = [2, 3, 4, 5, 6, 7]
# N_VALUES = [5]

# 쿼리 템플릿
TEMPLATES = {
    2: ["Tell me about '{t[0]}' and '{t[1]}'."],
    3: ["Tell me about '{t[0]}', '{t[1]}', and '{t[2]}'."],
    4: ["Tell me about '{t[0]}', '{t[1]}', '{t[2]}', and '{t[3]}'."],
    5: ["Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', and '{t[4]}'."],
    6: ["Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', and '{t[5]}'."],
    7: ["Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', and '{t[6]}'."]
    }

# TEMPLATES = {
#     2: [
#         "Tell me about '{t[0]}' and '{t[1]}'.",
#         "Summarize details of '{t[0]}' and '{t[1]}'.",
#         "What is the common relationship between '{t[0]}' and '{t[1]}'.",
#         "Compare and contrast '{t[0]}' with '{t[1]}'."
#     ],
#     3: [
#         "Tell me about '{t[0]}', '{t[1]}', and '{t[2]}'.",
#         "Explain the connection between '{t[0]}', '{t[1]}', and '{t[2]}'.",
#         "Summarize '{t[0]}', '{t[1]}', and '{t[2]}'."
#     ],
#     4: [
#         "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', and '{t[3]}'.",
#         "Provide an overview of '{t[0]}', '{t[1]}', '{t[2]}', and '{t[3]}'.",
#         "How are '{t[0]}', '{t[1]}', '{t[2]}', and '{t[3]}' related?"
#     ],
#     5: [
#         "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', and '{t[4]}'.",
#         "Summarize the following topics: '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', and '{t[4]}'.",
#         "What do '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', and '{t[4]}' have in common?"
#     ],
#     6: [
#         "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', and '{t[5]}'.",
#         "Summarize the following: '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', and '{t[5]}'.",
#         "Explain the relationship between '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', and '{t[5]}'."
#     ],
#     7: [
#         "Tell me about '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', and '{t[6]}'.",
#         "Summarize these topics: '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', and '{t[6]}'.",
#         "What connects '{t[0]}', '{t[1]}', '{t[2]}', '{t[3]}', '{t[4]}', '{t[5]}', and '{t[6]}'?"
#     ]
# }

print(f"=== Query Relatedness Experiment ===")
print(f"Model: {MODEL_ID}")
print(f"Bins: {NUM_BINS}, Target Samples/Bin: {SAMPLES_PER_BIN}")
print(f"====================================")

# ==========================================
# 1. 데이터 및 모델 로드
# ==========================================
print("\n[1/6] Loading cached corpus data...")
if not os.path.exists(LOAD_FILE):
    raise FileNotFoundError(f"Cached file not found: {LOAD_FILE}")

data = torch.load(LOAD_FILE)
corpus_embeddings = data["corpus_embeddings"] # (Num_Docs, Dim)
all_docs_titles = data["all_docs_titles"]
label_to_indices = data["label_to_indices"]

# [NEW] Role 정보 로드 (Positive / Hard Negative)
all_docs_roles = data.get("all_docs_roles", []) # 없으면 빈 리스트

# Role 정보가 없다면 기본적으로 모든 문서를 Positive로 간주하거나 경고 출력
if not all_docs_roles:
    print("Warning: 'all_docs_roles' not found in data. Assuming all docs are 'positive'.")
    all_docs_roles = ["positive"] * len(all_docs_titles)

# Positive Indices 추출 (Query Generation용)
positive_indices = [i for i, role in enumerate(all_docs_roles) if role == 'positive']
print(f" -> Found {len(positive_indices)} positive documents out of {len(all_docs_titles)}.")

device = "cuda:0" if torch.cuda.is_available() else "cpu"

print("\n[2/6] Loading Model...")
model = SentenceTransformer(
    MODEL_ID,
    device=device,
    model_kwargs={"attn_implementation": "sdpa", "torch_dtype": torch.float16},
    trust_remote_code=True
)

# GPU 이동
if torch.cuda.is_available():
    corpus_embeddings = corpus_embeddings.to(device, dtype=torch.float16)

# ==========================================
# 2. Atomic Query Embeddings 계산 (Relatedness 측정용)
# ==========================================
print("\n[3/6] Pre-computing Atomic Query Embeddings for all titles...")
# "Tell me about '{title}'" 형태의 쿼리 임베딩을 미리 다 구함.
# 이것들의 Pairwise Cosine Similarity 평균이 Relatedness가 됨.

atomic_queries = [f"Tell me about '{t}'." for t in all_docs_titles]

# 배치 처리로 인코딩
atomic_query_embeddings = model.encode(
    atomic_queries,
    prompt_name="query",
    batch_size=BATCH_SIZE * 2,
    show_progress_bar=True,
    convert_to_tensor=True,
    normalize_embeddings=True # Cosine Sim 계산을 위해 정규화
)

# ==========================================
# 3. 후보군 생성 및 Relatedness 계산
# ==========================================
print("\n[4/6] Generating Candidate Pool & Calculating Relatedness...")

candidates = []
total_pool_size = SAMPLES_PER_BIN * NUM_BINS * POOL_SIZE_MULTIPLIER

# 후보군 생성 (N값 고르게 분포, Intra/Inter 섞어서 다양한 Relatedness 확보)
# Inter(Random)은 Relatedness가 낮고, Intra(Same Label)는 높을 것으로 예상됨.
pbar = tqdm(total=total_pool_size, desc="Sampling Candidates")

while len(candidates) < total_pool_size:
    n = random.choice(N_VALUES)
    
    # 50% 확률로 Intra, 50% 확률로 Random Mix
    if random.random() < 0.5:
        # Intra-class (High Relatedness expected)
        # Positive 문서가 있는 라벨만 선택
        valid_labels = [l for l in label_to_indices if any(all_docs_roles[i] == 'positive' for i in label_to_indices[l])]
        if not valid_labels: continue

        label = random.choice(valid_labels)
        indices = label_to_indices[label]
        
        # Positive 문서만 필터링
        pos_indices = [i for i in indices if all_docs_roles[i] == 'positive']
        
        if len(pos_indices) < n: continue
        selected_indices = random.sample(pos_indices, n)
        q_type = "intra"
    else:
        # Random Mix (Low Relatedness expected)
        # 전체 Positive 문서 인덱스에서 랜덤 샘플링
        if len(positive_indices) < n: continue
        selected_indices = random.sample(positive_indices, n)
        q_type = "mixed"

    # Relatedness 계산 (Vectorized)
    # selected_indices에 해당하는 atomic embedding 가져오기
    # Shape: (N, Dim)
    vecs = atomic_query_embeddings[selected_indices]
    
    # Pairwise Similarity Matrix: (N, N)
    sim_matrix = torch.mm(vecs, vecs.T)
    
    # 상삼각 행렬(대각선 제외) 요소만 추출하여 평균 계산
    # nC2 개수
    triu_indices = torch.triu_indices(n, n, offset=1)
    pairwise_sims = sim_matrix[triu_indices[0], triu_indices[1]]
    relatedness = pairwise_sims.mean().item()
    
    candidates.append({
        "n": n,
        "gt_indices": selected_indices,
        "relatedness": relatedness,
        "type": q_type
    })
    pbar.update(1)

pbar.close()

# ==========================================
# 4. Binning 및 균등 샘플링 (Histogram Equalization)
# ==========================================
print("\n[5/6] Binning and Balancing Samples...")

# 전체 Relatedness 분포 확인
all_rel_scores = [c['relatedness'] for c in candidates]
min_rel, max_rel = min(all_rel_scores), max(all_rel_scores)
print(f" -> Relatedness Range: {min_rel:.4f} ~ {max_rel:.4f}")

# Bin 구간 설정 (Min~Max를 균등하게 나눔)
bins = np.linspace(min_rel, max_rel, NUM_BINS + 1)
bin_assignments = {i: [] for i in range(NUM_BINS)}

# 후보군을 Bin에 할당
for cand in candidates:
    score = cand['relatedness']
    # 어느 bin에 속하는지 찾기
    for i in range(NUM_BINS):
        # 마지막 bin은 포함되도록 (edge case)
        if bins[i] <= score < bins[i+1] or (i == NUM_BINS-1 and bins[i] <= score <= bins[i+1]):
            bin_assignments[i].append(cand)
            break

final_queries = []
bin_stats = {}

print(" -> Bin Statistics:")
for i in range(NUM_BINS):
    pool_in_bin = bin_assignments[i]
    # 구간별 목표 수만큼 랜덤 샘플링 (부족하면 전부 사용)
    k = min(len(pool_in_bin), SAMPLES_PER_BIN)
    selected = random.sample(pool_in_bin, k) if pool_in_bin else []
    
    # 최종 리스트에 추가 (Bin 정보 포함)
    for q in selected:
        q['bin_idx'] = i
        q['bin_range'] = f"{bins[i]:.2f}-{bins[i+1]:.2f}"
        
        # 실제 쿼리 텍스트 생성
        titles = [all_docs_titles[idx] for idx in q['gt_indices']]
        template = random.choice(TEMPLATES[q['n']])
        q['query_text'] = template.format(t=titles)
        
        final_queries.append(q)
    
    avg_rel = np.mean([x['relatedness'] for x in selected]) if selected else 0
    bin_stats[i] = {
        "range": f"{bins[i]:.2f}-{bins[i+1]:.2f}",
        "count": len(selected),
        "avg_rel": avg_rel
    }
    print(f"    Bin {i} ({bins[i]:.2f}~{bins[i+1]:.2f}): {len(selected)} samples (Avg Rel: {avg_rel:.3f})")

print(f" -> Total Queries Selected: {len(final_queries)}")

# ==========================================
# 5. 검색 및 평가
# ==========================================
print("\n[6/6] Encoding Composite Queries & Retrieving...")

queries_text = [q['query_text'] for q in final_queries]

# Composite Query Encoding
query_embeddings = model.encode(
    queries_text,
    prompt_name="query",
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_tensor=True
)

# Retrieval
SIMILARITY_BATCH_SIZE = 500
all_retrieved_indices = []

for start_idx in tqdm(range(0, len(query_embeddings), SIMILARITY_BATCH_SIZE), desc="Retrieving"):
    end_idx = min(start_idx + SIMILARITY_BATCH_SIZE, len(query_embeddings))
    batch_queries = query_embeddings[start_idx:end_idx]
    
    # Corpus와 유사도 계산
    sim_scores = model.similarity(batch_queries, corpus_embeddings)
    
    # Top-K (여기서는 넉넉히 30개, 평가 시 R@20 사용)
    _, topk_indices = torch.topk(sim_scores, k=TOP_K)
    all_retrieved_indices.append(topk_indices.cpu())
    
    del sim_scores, topk_indices
    torch.cuda.empty_cache()

top_k_indices_list = torch.cat(all_retrieved_indices, dim=0).numpy().tolist()

# 메트릭 계산 및 결과 정리
results_by_bin = {i: [] for i in range(NUM_BINS)}

for i, q_data in enumerate(final_queries):
    retrieved = top_k_indices_list[i]
    gt_ids = q_data['gt_indices']
    bin_idx = q_data['bin_idx']
    
    # Rank 계산
    ranks = []
    for gt in gt_ids:
        try:
            rank = retrieved.index(gt) + 1
        except ValueError:
            rank = -1
        ranks.append(rank)
    
    # Strict Recall @ 20 여부 (모든 정답이 20위 안에 들어야 함)
    is_success = all(0 < r <= 20 for r in ranks)
    
    q_data['retrieved_indices'] = retrieved
    q_data['ranks'] = ranks
    q_data['success_r20'] = is_success
    
    results_by_bin[bin_idx].append(is_success)

# ==========================================
# 6. 결과 시각화 및 저장
# ==========================================
print("\n=== Saving Results ===")

# 그래프 데이터 준비
bin_labels = []
recall_scores = []
x_centers = []

for i in range(NUM_BINS):
    successes = results_by_bin[i]
    if not successes:
        recall = 0
    else:
        recall = sum(successes) / len(successes)
    
    center = (bins[i] + bins[i+1]) / 2
    x_centers.append(center)
    bin_labels.append(f"{bins[i]:.2f}\n~\n{bins[i+1]:.2f}")
    recall_scores.append(recall)

# Plotting
plt.figure(figsize=(10, 6))
bars = plt.bar(x_centers, recall_scores, width=(bins[1]-bins[0])*0.8, color='skyblue', edgecolor='black', alpha=0.7)

# 선 그래프 추가 (추세선)
plt.plot(x_centers, recall_scores, marker='o', color='red', linestyle='-', linewidth=2, label='Trend')

plt.xlabel('Average Pairwise Relatedness (Atomic Query Similarity)')
plt.ylabel('Strict Recall @ 20')
plt.title(f'Retrieval Performance by Query Relatedness (N=3~7 Mixed)\nTarget Samples per Bin: {SAMPLES_PER_BIN}')
plt.grid(True, alpha=0.3, axis='y')
plt.ylim(0, 1.05)

# X축 틱 설정 (Bin Center 대신 구간 표시가 좋을 수도 있지만, 연속성을 위해 Center 사용)
# plt.xticks(x_centers, bin_labels) 

for rect, score, count in zip(bars, recall_scores, [bin_stats[i]['count'] for i in range(NUM_BINS)]):
    height = rect.get_height()
    plt.text(rect.get_x() + rect.get_width()/2., height + 0.01,
             f'{score:.2f}\n(n={count})',
             ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plot_path = os.path.join(OUTPUT_DIR, "relatedness_recall_plot.png")
plt.savefig(plot_path)
plt.close()

# JSON 저장
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    # NumPy 타입 호환성을 위해 변환 필요할 수 있음
    json.dump(final_queries, f, indent=2, default=lambda x: int(x) if isinstance(x, (np.integer, int)) else float(x))

print(f" -> Metrics Plot saved to: {plot_path}")
print(f" -> Raw Results saved to: {OUTPUT_FILE}")