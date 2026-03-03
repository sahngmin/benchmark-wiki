import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import itertools
import random
from typing import List, Dict, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import os
import argparse

# ==========================================
# 0. Setup & Data Loading
# ==========================================
# RAW_DATA will be loaded in main

# ==========================================
# 1. Topology Builder (Graph Construction)
# ==========================================
def build_taxonomy_graph(data):
    G = nx.Graph()
    for node in data:
        G.add_node(node['id'], title=node['title'], depth=node['depth'], sentences=node['sentences'])
        if node['parent_id']:
            G.add_edge(node['id'], node['parent_id'])
    return G

def get_tree_distance(G, node_id_a, node_id_b):
    try:
        return nx.shortest_path_length(G, source=node_id_a, target=node_id_b)
    except:
        return float('inf')

# ==========================================
# 2. Query Generator (Template-based)
# ==========================================
class QueryGenerator:
    """Generates composite queries using predefined templates for fast feasibility check."""
    
    QUERY_TEMPLATES = [
        "Tell me about {A} and {B}.",
        "Provide a comprehensive overview of both {A} and {B}.",
        "I need information regarding {A} as well as {B}.",
        "What are the key concepts defined in {A} and {B}?",
        "Summarize the main points of {A} and {B}.",
        "Explain the fundamental principles of {A} and {B}.",
        "Cover the essential topics within {A} and {B}.",
        "I am researching {A} and {B}. Please provide details on both.",
        "Describe the core ideas behind {A} and {B}.",
        "List the defining characteristics of {A} and {B}."
    ]

    SINGLE_QUERY_TEMPLATES = [
        "Tell me about {A}.",
        "Provide an overview of {A}.",
        "What is {A}?",
        "Explain {A}.",
        "Describe {A}."
    ]

    def __init__(self):
        print(f"⚡ Loading Query Generator: Template-based Random Sampling...")
        
    def generate_composite_query_batch(self, pairs: List[Tuple[str, str]], batch_size=32) -> List[str]:
        """Generate queries by randomly sampling templates and filling them with node titles."""
        results = []
        
        for title_a, title_b in pairs:
            # Randomly select 3 templates (or less if fewer available) but here we need 1 query per pair in the batch flow.
            # However, the user request mentioned "randomly sample 3 templates... to complete the query".
            # If the intent is to create 1 query per pair using 1 random template, we pick 1.
            # If the intent is to ensemble, the current architecture expects 1 query string per item.
            # Given "num_queries_per_pair=5" in the main loop, we are already doing 5 variations.
            # So for each call here, we just pick 1 random template per pair.
            
            template = random.choice(self.QUERY_TEMPLATES)
            query = template.format(A=title_a, B=title_b)
            results.append(query)
                
        return results

    def generate_single_query_batch(self, nodes: List[str], batch_size=32) -> List[str]:
        """Generate single-concept queries."""
        results = []
        for title in nodes:
            template = random.choice(self.SINGLE_QUERY_TEMPLATES)
            query = template.format(A=title)
            results.append(query)
        return results

# ==========================================
# 3. Embedding Engine
# ==========================================
class RetrievalSystem:
    def __init__(self, model_id="Qwen/Qwen3-Embedding-4B"):
        print(f"⚡ Loading Model: {model_id}...")
        # Note: trust_remote_code=True is often required for new architectures like Qwen
        self.model = SentenceTransformer(model_id, trust_remote_code=True)
        self.corpus_embeddings = None
        self.corpus_index = [] # List of {'id': node_id, 'text': sentence}

    def index_documents(self, data):
        """Flattens nodes into sentence chunks and embeds them"""
        sentences = []
        for node in data:
            for sent in node['sentences']:
                self.corpus_index.append({
                    'node_id': node['id'],
                    'title': node['title'],
                    'text': sent
                })
                sentences.append(sent)
        
        print(f"📚 Encoding {len(sentences)} document chunks...")
        self.corpus_embeddings = self.model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)

    def retrieve_batch(self, queries: List[str], top_k=10, batch_size=32):
        """Retrieve top-k documents for a batch of queries."""
        print(f"   Embedding {len(queries)} queries...")
        query_embeddings = self.model.encode(queries, convert_to_numpy=True, normalize_embeddings=True, batch_size=batch_size)
        
        # Matrix multiplication for similarity: (Num_Queries, Dim) @ (Dim, Num_Docs) -> (Num_Queries, Num_Docs)
        similarities = np.dot(query_embeddings, self.corpus_embeddings.T)
        
        # Get Top-K indices for each query
        # argsort is slow for large matrices, argpartition is faster for top-k
        # We want indices of top-k largest elements
        # For simplicity with numpy, we can loop or use partitions. 
        # Since Num_Docs is small (~170*5), standard argsort is fine.
        
        batch_results = []
        for i in range(len(queries)):
            sims = similarities[i]
            top_indices = np.argsort(sims)[::-1][:top_k]
            
            docs = []
            for idx in top_indices:
                docs.append(self.corpus_index[idx])
            batch_results.append(docs)
            
        return batch_results

    def retrieve(self, query: str, top_k=10):
        query_embedding = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        similarities = cosine_similarity(query_embedding, self.corpus_embeddings)[0]
        
        # Get Top-K indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append(self.corpus_index[idx])
        return results

# ==========================================
# 4. Experiment Runner
# ==========================================
def run_composition_experiment(graph, retriever, query_generator, data, num_queries_per_pair=10):
    # 0. Baseline: Single Node Performance
    print("📉 Calculating Baseline Single-Node Performance...")
    unique_nodes = list(graph.nodes(data=True)) # [(id, data), ...]
    
    single_node_scores = {} # node_id -> average score
    
    # We want to run multiple queries per node to get a stable average
    single_queries_data = []
    for node_id, node_data in unique_nodes:
        for _ in range(num_queries_per_pair):
            single_queries_data.append({
                "node_id": node_id,
                "title": node_data['title']
            })
            
    single_titles = [x['title'] for x in single_queries_data]
    generated_single_queries = query_generator.generate_single_query_batch(single_titles)
    
    print(f"   Retrieving {len(generated_single_queries)} single-concept queries...")
    single_retrieved_batch = retriever.retrieve_batch(generated_single_queries, top_k=3, batch_size=32)
    
    # Score Single Queries
    node_accumulated_scores = {n[0]: [] for n in unique_nodes}
    
    for i, item in enumerate(single_queries_data):
        node_id = item['node_id']
        retrieved = single_retrieved_batch[i]
        
        # Hit if retrieved doc belongs to this node
        hits = 0
        for doc in retrieved:
            if doc['node_id'] == node_id:
                hits += 1
        
        score = hits / len(retrieved) if retrieved else 0
        node_accumulated_scores[node_id].append(score)
        
    for node_id, scores in node_accumulated_scores.items():
        single_node_scores[node_id] = np.mean(scores)
        
    print(f"   Baseline calculated for {len(single_node_scores)} nodes.")

    node_ids = [n['id'] for n in data]
    pairs = list(itertools.combinations(node_ids, 2)) # All unique pairs
    
    print(f"🧪 Preparing datasets for {len(pairs)} node pairs x {num_queries_per_pair} queries...")
    
    # 1. Dataset Construction (Flatten all experiments)
    experiment_data = []
    
    for id_a, id_b in pairs:
        node_a = graph.nodes[id_a]
        node_b = graph.nodes[id_b]
        distance = get_tree_distance(graph, id_a, id_b)
        
        for _ in range(num_queries_per_pair):
            sent_a = random.choice(node_a['sentences'])
            sent_b = random.choice(node_b['sentences'])
            experiment_data.append({
                "node_a_id": id_a,
                "node_b_id": id_b,
                "node_a_title": node_a['title'],
                "node_b_title": node_b['title'],
                "distance": distance,
                "sent_a": sent_a,
                "sent_b": sent_b
            })
            
    # 2. Batch Query Generation
    print("🚀 Running Template-based Query Generation...")
    # For template-based generation, we use node titles instead of sentences
    title_pairs = [(item['node_a_title'], item['node_b_title']) for item in experiment_data]
    generated_queries = query_generator.generate_composite_query_batch(title_pairs, batch_size=32)
    
    # 3. Batch Retrieval
    print("🔍 Running Batch Retrieval...")
    batch_retrieved_docs = retriever.retrieve_batch(generated_queries, top_k=6, batch_size=32)
    
    # 4. Score Calculation & Aggregation
    print("📊 Calculating Scores...")
    
    # Group scores by pair (id_a, id_b) to average them
    pair_scores_map = {} # (id_a, id_b) -> [scores]
    pair_meta_map = {}   # (id_a, id_b) -> metadata
    
    for i, item in enumerate(experiment_data):
        id_a = item['node_a_id']
        id_b = item['node_b_id']
        pair_key = (id_a, id_b)
        
        retrieved_docs = batch_retrieved_docs[i]
        
        hits = 0
        for doc in retrieved_docs:
            if doc['node_id'] == id_a or doc['node_id'] == id_b:
                hits += 1
        
        score = hits / len(retrieved_docs) if retrieved_docs else 0
        
        if pair_key not in pair_scores_map:
            pair_scores_map[pair_key] = []
            pair_meta_map[pair_key] = {
                "node_a": item['node_a_title'],
                "node_b": item['node_b_title'],
                "node_a_id": id_a,
                "node_b_id": id_b,
                "distance": item['distance']
            }
        
        pair_scores_map[pair_key].append(score)
        
    # Finalize Results
    final_results = []
    for pair_key, scores in pair_scores_map.items():
        meta = pair_meta_map[pair_key]
        avg_score = np.mean(scores)
        
        # Calculate baseline for this pair
        score_a = single_node_scores.get(meta['node_a_id'], 0)
        score_b = single_node_scores.get(meta['node_b_id'], 0)
        baseline = (score_a + score_b) / 2.0

        final_results.append({
            "node_a": meta['node_a'],
            "node_b": meta['node_b'],
            "distance": meta['distance'],
            "avg_score": avg_score,
            "baseline_score": baseline
        })

    return pd.DataFrame(final_results)

# ==========================================
# 5. Visualization
# ==========================================
def plot_results(df, output_path):
    plt.figure(figsize=(10, 6))
    
    # Melt for seaborn hue plotting
    df_melted = df.melt(id_vars=['distance'], value_vars=['avg_score', 'baseline_score'], 
                        var_name='Query Type', value_name='Score')
    
    # Rename for cleaner legend
    df_melted['Query Type'] = df_melted['Query Type'].replace({
        'avg_score': 'Composite (A & B)', 
        'baseline_score': 'Baseline (Single A/B)'
    })
    
    # Point plot with hue
    sns.pointplot(x='distance', y='Score', hue='Query Type', data=df_melted, 
                  markers=['o', 's'], linestyles=['-', '--'], errorbar=None)
    
    plt.title('Performance of Dense Retrieval: Composite vs Single Queries', fontsize=14, fontweight='bold')
    plt.xlabel('Tree Distance (Semantic Gap)', fontsize=12)
    plt.ylabel('Top-k Retrieval Success Score', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(0, 1.1)
    plt.legend(title="Query Type")
    
    # Save
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n📈 Graph saved to {output_path}")
    # plt.show() # Disabled for batch execution consistency

# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run query composition experiment.")
    parser.add_argument("--input_path", type=str, default='w1exp4_benchmark_science_d5b4/docs.json', help="Path to input docs.json file")
    parser.add_argument("--output_path", type=str, default="topo_rag_distance_analysis.png", help="Path to save output plot")
    
    args = parser.parse_args()
    
    print(f"📂 Loading data from {args.input_path}...")
    try:
        RAW_DATA = json.load(open(args.input_path, 'r', encoding='utf-8'))
    except FileNotFoundError:
        print(f"❌ Error: File not found at {args.input_path}")
        exit(1)

    # 1. Build Graph
    G = build_taxonomy_graph(RAW_DATA)
    
    # 2. Init Query Generator (Template-based for fast check)
    query_generator = QueryGenerator()
    
    # 3. Init Retrieval System
    # Note: If Qwen model is too heavy or requires auth, swap string here. 
    # Provided string is used as requested.
    try:
        retriever = RetrievalSystem("Qwen/Qwen3-Embedding-4B")
    except Exception as e:
        print(f"⚠️ Model load failed (likely memory or key issue). Fallback to standard model for demo.")
        retriever = RetrievalSystem("sentence-transformers/all-MiniLM-L6-v2")
    
    retriever.index_documents(RAW_DATA)
    
    # 4. Run Experiments
    df_results = run_composition_experiment(G, retriever, query_generator, RAW_DATA, num_queries_per_pair=5)
    
    # 5. Display & Plot
    print("\n📊 Experiment Results Summary:")
    print(df_results.groupby('distance')['avg_score'].describe())
    
    plot_results(df_results, os.path.join(os.path.dirname(args.input_path), args.output_path))