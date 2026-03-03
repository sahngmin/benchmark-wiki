import argparse
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sentence_transformers import SentenceTransformer

class ClusterVisualizer:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.log_path = os.path.join(output_dir, "results_distances.txt")
        
        # 로그 파일 초기화 (덮어쓰기)
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write("=== Benchmark Analysis Report ===\n\n")
            
        # 가벼운 임베딩 모델 로드 (CPU에서도 빠름)
        print("📊 Loading Embedding Model (Qwen3-Embedding-4B)...")
        # 실제 환경에 모델이 없으면 all-MiniLM-L6-v2로 fallback
        try:
             self.embedder = SentenceTransformer("Qwen/Qwen3-Embedding-4B")
        except:
             print("⚠️ Qwen3-Embedding-4B load failed, falling back to all-MiniLM-L6-v2")
             self.embedder = SentenceTransformer('all-MiniLM-L6-v2')

    def log(self, message: str):
        """Print message to console and append to log file."""
        print(message)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(message + "\n")

    def visualize(self, docs_path: str):
        print(f"📉 Reading data from {docs_path}...")
        try:
            with open(docs_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except FileNotFoundError:
            print(f"❌ Error: {docs_path} not found.")
            return

        # Depth 별로 데이터 그룹화
        depth_groups = {}
        for item in data:
            d = item.get('depth', 0)
            if d not in depth_groups:
                depth_groups[d] = []
            depth_groups[d].append(item)

        # 각 Depth 별로 시각화 수행
        for depth, items in sorted(depth_groups.items()):
            self.log(f"\n🎨 Processing Depth Level {depth} (Nodes: {len(items)})...")
            
            # 1. Flatten Data for this Depth
            sentences = []
            labels = []
            node_names = []
            
            for item in items:
                for sent in item['sentences']:
                    sentences.append(sent)
                    labels.append(item['id'])
                    node_names.append(item['title'])

            if not sentences:
                continue
            
            # 노드가 1개면 클러스터링 시각화 의미가 없으므로 스킵
            if len(set(labels)) < 2:
                self.log(f"   Skipping Depth {depth} (Only 1 node: {node_names[0]})")
                continue

            # 2. Generate Embeddings
            self.log(f"   Generating embeddings for {len(sentences)} sentences...")
            embeddings = self.embedder.encode(sentences)

            # 3. KNN Consistency Score
            k = 5
            # 이웃 수가 전체 샘플 수보다 많으면 조정
            n_neighbors = min(k, len(sentences))
            if n_neighbors < 2:
                self.log("   Not enough samples for KNN.")
                continue

            nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='ball_tree').fit(embeddings)
            distances, indices = nbrs.kneighbors(embeddings)

            correct_counts = 0
            total_neighbors = 0

            for i, neighbors in enumerate(indices):
                self_label = labels[i]
                # check neighbors (excluding self at index 0)
                for n_idx in neighbors[1:]:
                    if labels[n_idx] == self_label:
                        correct_counts += 1
                    total_neighbors += 1
            
            consistency_score = correct_counts / total_neighbors if total_neighbors > 0 else 0
            self.log(f"   ✅ Depth {depth} KNN Consistency: {consistency_score:.4f}")

            # 4. t-SNE
            self.log(f"   Running t-SNE for Depth {depth}...")
            perplexity = min(30, len(sentences)-1)
            if perplexity < 5: perplexity = max(1, len(sentences)-1) # 예외 처리
            
            tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
            reduced_vecs = tsne.fit_transform(embeddings)

            # 5. Plotting
            plt.figure(figsize=(12, 10))
            unique_labels = list(set(node_names))
            colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
            color_map = dict(zip(unique_labels, colors))

            for name in unique_labels:
                indices_to_plot = [i for i, x in enumerate(node_names) if x == name]
                points = reduced_vecs[indices_to_plot]
                plt.scatter(points[:, 0], points[:, 1], label=name, alpha=0.7, s=60, edgecolors='w')

            plt.title(f"Level {depth} Taxonomy Clustering\nKNN Consistency: {consistency_score:.3f}", fontsize=15)
            plt.xlabel("t-SNE Dim 1")
            plt.ylabel("t-SNE Dim 2")
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., fontsize='small', title="Nodes")
            plt.tight_layout()

            save_path = os.path.join(self.output_dir, f"cluster_level_{depth}.png")
            plt.savefig(save_path, dpi=300)
            self.log(f"   🖼️ Saved Depth {depth} visualization to {save_path}")
            plt.close()

            # 6. Distance Analysis (Centroid-based)
            self.analyze_distances(depth, embeddings, labels, items)

    def analyze_distances(self, depth, embeddings, labels, items):
        """GT 클러스터 간의 거리 분석 (Intra-family vs Inter-family)"""
        if depth < 1:
            return

        self.log(f"   📏 Analyzing Cluster Distances for Depth {depth}...")
        
        # 1. Calculate Centroids per Node
        node_centroids = {}
        node_parent_map = {}
        
        # Map label(node_id) to parent_id
        for item in items:
            node_parent_map[item['id']] = item.get('parent_id')

        # Group embeddings by label
        unique_labels = list(set(labels))
        for label in unique_labels:
            indices = [i for i, x in enumerate(labels) if x == label]
            cluster_embeddings = embeddings[indices]
            centroid = np.mean(cluster_embeddings, axis=0)
            node_centroids[label] = centroid

        if len(node_centroids) < 2:
            return

        # 2. Calculate Pairwise Distances between Centroids
        centroids = list(node_centroids.values())
        ids = list(node_centroids.keys())
        
        # Cosine Distance = 1 - Cosine Similarity
        # Normalize centroids for cosine distance calculation
        centroids_norm = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
        # Similarity matrix (N x N)
        similarity_matrix = np.dot(centroids_norm, centroids_norm.T)
        # Distance matrix (N x N)
        dist_matrix = 1 - similarity_matrix

        # 3. Separate Intra-family (Siblings) vs Inter-family (Cousins)
        intra_family_dists = []
        inter_family_dists = []

        count = len(ids)
        for i in range(count):
            for j in range(i + 1, count):
                id_a = ids[i]
                id_b = ids[j]
                dist = dist_matrix[i, j]
                
                parent_a = node_parent_map.get(id_a)
                parent_b = node_parent_map.get(id_b)

                # 루트의 자식들(Depth 1)은 모두 같은 부모(Root)를 공유하므로 Intra-family만 존재
                # 하지만 로직상 비교
                if parent_a and parent_b and parent_a == parent_b:
                    intra_family_dists.append(dist)
                else:
                    inter_family_dists.append(dist)

        # 4. Report Results
        avg_intra = np.mean(intra_family_dists) if intra_family_dists else 0.0
        avg_inter = np.mean(inter_family_dists) if inter_family_dists else 0.0
        
        self.log(f"      🔹 Average Distance between ALL Clusters: {np.mean(dist_matrix[np.triu_indices(count, k=1)]):.4f}")
        
        if depth >= 1: # Depth 1도 형제간 거리이므로 의미 있음
            self.log(f"      👨‍👩‍👧 Sibling Clusters (Same Parent) Avg Dist: {avg_intra:.4f} (Count: {len(intra_family_dists)})")
            
        if depth >= 2: # Depth 2 이상부터 사촌(Inter-family) 존재
            self.log(f"      👥 Non-Sibling Clusters (Diff Parent) Avg Dist: {avg_inter:.4f} (Count: {len(inter_family_dists)})")
            
            if avg_intra > 0 and avg_inter > 0:
                ratio = avg_inter / avg_intra
                self.log(f"      ⚖️  Ratio (Inter / Intra): {ratio:.4f} (Higher is better: siblings are tighter than cousins)")


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze and visualize benchmark embeddings.")
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing the benchmark data (docs.json).",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
    print("\n🔍 Starting Analysis Phase...")
    visualizer = ClusterVisualizer(args.input_dir)
    docs_path = os.path.join(args.input_dir, "docs.json")
    visualizer.visualize(docs_path)

