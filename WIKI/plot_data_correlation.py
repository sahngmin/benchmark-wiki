import json
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# 1. Configuration & Data Loading
# ---------------------------------------------------------
DATA_PATH = "/home/spatial/workspace/benchmark_icml/WIKI/data/dbpedia_style_400topics_v9_cherry.jsonl"
MAPPING_PATH = "/home/spatial/workspace/benchmark_icml/WIKI/data/topic_cluster_mapping.json"
MODEL_NAME = "/home/spatial/workspace/benchmark_icml/models/Qwen3-Embedding-0.6B"  


def load_data(filepath):
    """Loads jsonl data and returns a DataFrame."""
    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                # 'positive' role만 사용하여 클러스터의 대표성을 확보 (노이즈 제거)
                if data.get('role') == 'positive': 
                    records.append(data)
            except json.JSONDecodeError:
                continue
    return pd.DataFrame(records)

# ---------------------------------------------------------
# 2. Embedding Extraction
# ---------------------------------------------------------
def compute_cluster_embeddings(df, model_name):
    """
    Computes the centroid embedding for each cluster with sampling.
    Sampling: Max 5 topics per cluster, Max 5 documents per topic.
    """
    print(f"Loading model: {model_name}...")
    model = SentenceTransformer(model_name, trust_remote_code=True)
    
    # Load mapping
    mapping = {}
    if os.path.exists(MAPPING_PATH):
        with open(MAPPING_PATH, 'r', encoding='utf-8') as f:
            mapping = json.load(f)
    
    # Sort keys nicely (Cluster_0, Cluster_1, ..., Cluster_19)
    unique_cluster_keys = df['cluster_name'].unique()
    
    def sort_key(x):
        try:
            parts = x.split('_')
            if len(parts) > 1 and parts[1].isdigit():
                return (0, int(parts[1]))
        except:
            pass
        return (1, x)
        
    unique_cluster_keys = sorted(unique_cluster_keys, key=sort_key)
    
    cluster_centroids = []
    labels = []
    
    print("Computing embeddings with sampling...")
    for cluster_key in unique_cluster_keys:
        cluster_df = df[df['cluster_name'] == cluster_key]
        
        # 1. Sample Topics (Max 5)
        unique_topics = cluster_df['topic_name'].unique()
        if len(unique_topics) > 5:
            selected_topics = np.random.choice(unique_topics, 5, replace=False)
        else:
            selected_topics = unique_topics
            
        # 2. Sample Documents (Max 5 per topic)
        sampled_texts = []
        for topic in selected_topics:
            topic_docs = cluster_df[cluster_df['topic_name'] == topic]
            if len(topic_docs) > 5:
                # Use pandas sample for convenience
                topic_docs = topic_docs.sample(5)
            
            sampled_texts.extend(topic_docs['content'].tolist())
            
        if not sampled_texts:
            print(f"Warning: No text found for {cluster_key}")
            continue
            
        # Batch Encode
        # model.encode handles batching internally, but passing a list is fine
        embeddings = model.encode(sampled_texts, show_progress_bar=False)
        
        # Compute Centroid (Mean pooling)
        centroid = np.mean(embeddings, axis=0)
        cluster_centroids.append(centroid)
        
        # Map label
        label = mapping.get(cluster_key, cluster_key)
        labels.append(label)
        
    return labels, np.array(cluster_centroids)

# ---------------------------------------------------------
# 3. Visualization
# ---------------------------------------------------------
def plot_correlation_heatmap(labels, embeddings, output_file="figure_heatmap_real.pdf"):
    """
    Plots the cosine similarity matrix between cluster centroids.
    """
    # Compute Cosine Similarity Matrix
    # (Vectors are already normalized by SentenceTransformer usually, but let's be safe)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized_emb = embeddings / (norms + 1e-9)
    sim_matrix = np.dot(normalized_emb, normalized_emb.T)
    
    # Plotting
    plt.figure(figsize=(12, 10))
    sns.set(font_scale=1.1)
    
    # Draw Heatmap
    ax = sns.heatmap(sim_matrix, 
                     xticklabels=labels, yticklabels=labels,
                     cmap="RdBu_r", vmin=0, vmax=1, # 0~1 사이로 고정하여 직교성 강조
                     linewidths=0.5, linecolor='white',
                     cbar_kws={'label': 'Cosine Similarity (Centroid)'})
    
    # Style Polish
    # plt.title(r"Semantic Relatedness ($\rho$) between Domains (Qwen Embeddings)", fontsize=16, pad=20, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, format='pdf', bbox_inches='tight')
    print(f"Heatmap saved to {output_file}")

# ---------------------------------------------------------
# Main Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    # 1. Load Data
    df = load_data(DATA_PATH)
    print(f"Loaded {len(df)} positive samples from {DATA_PATH}")
    
    # 2. Compute Embeddings
    # 실제 Qwen 모델 사용. 리소스 부족시 'all-MiniLM-L6-v2' 등으로 테스트 가능.
    clusters, embeddings = compute_cluster_embeddings(df, MODEL_NAME)
    
    # 3. Plot
    plot_correlation_heatmap(clusters, embeddings, "ICML_Figure_3_Heatmap.pdf")