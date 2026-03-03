import json
import re
import os
import torch
import sys
from tqdm import tqdm
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import numpy as np

# Add parent directory to path to allow importing data.topic_config
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from data.topic_config_curr import TOPIC_CONFIG
except ImportError:
    # Fallback if running from a different directory structure
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    from topic_config_curr import TOPIC_CONFIG

# ==========================================
# Configuration
# ==========================================
JSONL_PATH = "WIKI/data/dbpedia_style_400topics_v9.jsonl"
EMBEDDING_PATH = "WIKI/embeddings_cache_Qwen3-Embedding-0.6B_v9/corpus_embeddings.pt"
MODEL_NAME = "/home/spatial/workspace/benchmark_icml/models/Qwen3-Embedding-0.6B"
TARGET_COUNT = 200
ASSIGNED_TOPIC_GROUP_SIZE = 20
MIN_CONTENT_LENGTH = 500
ANALYSIS_CHAR_LIMIT = 6000
SAVE_CHAR_LIMIT = 6000
MIN_SCORE_THRESHOLD = 3

# Regex for date titles (Exact Month + Number) OR (Exact Month only)
# Ensures "August 22" matches, "August" matches, but "Augustin-Jean Fresnel" or "July 2009 lunar eclipse" do NOT.
DATE_TITLE_REGEX = re.compile(r'^(January|February|March|April|May|June|July|August|September|October|November|December)(\s\d{1,2})?$', re.IGNORECASE)

# Reuse regex map from 1_install_topics
topic_regex_map = {}
for t_id, config in TOPIC_CONFIG.items():
    patterns = [r'\b' + re.escape(k) + r'\b' for k in config['keywords']]
    topic_regex_map[t_id] = re.compile('|'.join(patterns), re.IGNORECASE)

# ==========================================
# Helpers
# ==========================================
def get_clean_content(text):
    if not text: return ""
    text = re.sub(r'\n+', '\n', text).strip()
    text = re.sub(r'[\x00-\x09\x0b\x0c\x0e-\x1f\x7f]', '', text)
    text = re.sub(r'(?:,\s*){2,}', ', ', text)
    footer_markers = ["See also", "References", "External links", "Further reading"]
    for marker in footer_markers:
        idx = text.rfind(f"\n{marker}")
        if idx != -1:
            text = text[:idx]
    return text

def is_noise_document(title, content):
    title_lower = title.lower()
    if any(x in title_lower for x in ["(disambiguation)", "list of", "timeline of", "index of"]):
        return True
    if DATE_TITLE_REGEX.match(title):
        return True
    if len(content) < MIN_CONTENT_LENGTH:
        return True
    return False

def is_valid_end_segment(text):
    if not text: return False
    if text[-1] not in ['.', '!', '?', '"', "'", ')', ']', '}']:
        return False
    tail = text[-50:]
    if re.search(r'\b(and|or|but|because|however|although)\s*[.!?]["\']?$', tail, re.IGNORECASE):
        return False
    if re.search(r'[,;]\s*[,;]', tail):
        return False
    return True

def truncate_to_paragraph_boundary(text, limit):
    if len(text) <= limit: return text
    candidate = text[:limit]
    search_pos = len(candidate)
    min_length = int(limit * 0.5)
    while search_pos > min_length:
        last_newline = candidate.rfind('\n', 0, search_pos)
        if last_newline == -1: break
        cut_text = candidate[:last_newline].strip()
        if is_valid_end_segment(cut_text): return cut_text
        search_pos = last_newline
    search_pos = len(candidate)
    while search_pos > min_length:
        last_punct = -1
        for char in ['.', '!', '?', '"', "'", ')', ']', '}']:
            idx = candidate.rfind(char, 0, search_pos)
            if idx > last_punct: last_punct = idx
        if last_punct == -1: break
        cut_text = candidate[:last_punct+1]
        if is_valid_end_segment(cut_text): return cut_text
        search_pos = last_punct
    last_punct = -1
    for char in ['.', '!', '?']:
        idx = candidate.rfind(char)
        if idx > last_punct: last_punct = idx
    if last_punct != -1: return candidate[:last_punct+1]
    return candidate

def calculate_score_fast(title, content, regex):
    score = 0
    if regex.search(title): score += 5
    matches = regex.findall(content[:ANALYSIS_CHAR_LIMIT])
    score += len(matches)
    return score

# ==========================================
# Main Logic
# ==========================================
def main():
    print("🚀 Starting Data Refinement Process...")
    
    # 1. Filter existing JSONL
    print(f"Reading {JSONL_PATH}...")
    kept_docs = []
    removed_ids_original_indices = [] # indices in the original file
    removed_counts_by_topic = {} # t_id -> count
    
    with open(JSONL_PATH, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    original_count = len(lines)
    keep_mask = np.zeros(original_count, dtype=bool)
    
    print(f"Scanning {original_count} documents for exact date titles...")
    for i, line in enumerate(lines):
        if not line.strip(): continue
        try:
            doc = json.loads(line)
            title = doc.get('title', '')
            t_id = doc.get('topic_id')
            
            if DATE_TITLE_REGEX.match(title):
                removed_ids_original_indices.append(i)
                if t_id is not None:
                    removed_counts_by_topic[t_id] = removed_counts_by_topic.get(t_id, 0) + 1
                print(f"Removing: {title} (Topic: {t_id})")
            else:
                kept_docs.append(doc)
                keep_mask[i] = True
        except json.JSONDecodeError:
            pass
            
    print(f"✅ Removed {len(removed_ids_original_indices)} documents.")
    print(f"✅ Kept {len(kept_docs)} documents.")
    
    # 2. Identify missing needs
    # Strict requirement: ONLY replenish what was removed.
    missing_needs = removed_counts_by_topic.copy()
    total_missing = sum(missing_needs.values())
            
    if total_missing == 0:
        print("🎉 No documents removed! Exiting early.")
        return

    print(f"📊 Need to collect {total_missing} new documents to replace removed ones across {len(missing_needs)} topics.")
    
    # 3. Collect new documents
    new_docs = []
    if total_missing > 0:
        print("🌐 Loading Wikipedia Stream...")
        dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
        
        pbar = tqdm(total=total_missing, desc="Collecting Replacements")
        
        # Track completion
        # We need to decrement missing_needs until all are 0
        
        for i, wiki_doc in enumerate(dataset):
            # Check if we are done
            if sum(missing_needs.values()) <= 0:
                break
                
            title = wiki_doc['title']
            raw_text = wiki_doc['text']
            
            # Pre-filter
            content = get_clean_content(raw_text)
            if is_noise_document(title, content):
                continue
                
            # Check against needed topics
            best_topic_id = -1
            max_score = 0
            
            # Optimization: Check only needed topics
            active_topics = [t_id for t_id, count in missing_needs.items() if count > 0]
            
            for topic_id in active_topics:
                regex = topic_regex_map[topic_id]
                score = calculate_score_fast(title, content, regex)
                
                if score > max_score:
                    max_score = score
                    best_topic_id = topic_id
                    if max_score >= 10: break
            
            if best_topic_id != -1 and max_score >= MIN_SCORE_THRESHOLD:
                # Add to new docs
                cluster_id = int(best_topic_id) // ASSIGNED_TOPIC_GROUP_SIZE
                
                # Create doc entry
                # ID will be temporary, we will re-index later if needed or append
                doc_entry = {
                    "id": f"wiki_new_{len(new_docs)}", 
                    "topic_id": best_topic_id,
                    "cluster_id": cluster_id,
                    "cluster_name": f"Cluster_{cluster_id}", 
                    "topic_name": TOPIC_CONFIG[best_topic_id]['name'],
                    "score": max_score,
                    "title": title,
                    "content": truncate_to_paragraph_boundary(content, SAVE_CHAR_LIMIT),
                    "url": wiki_doc['url']
                }
                
                new_docs.append(doc_entry)
                
                # Update counters
                missing_needs[best_topic_id] -= 1
                pbar.update(1)
        
        pbar.close()
        print(f"✅ Collected {len(new_docs)} new documents.")

    # 4. Save updated JSONL
    print(f"💾 Saving updated JSONL to {JSONL_PATH}...")
    final_docs = kept_docs + new_docs
    
    # Re-assign IDs to be clean/sequential
    for idx, doc in enumerate(final_docs):
        doc['id'] = f"wiki_{idx}"
    
    with open(JSONL_PATH, 'w', encoding='utf-8') as f:
        for doc in final_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            
    # 5. Update Embeddings
    print(f"🔄 Updating Embeddings in {EMBEDDING_PATH}...")
    
    # Load old embeddings
    if not os.path.exists(EMBEDDING_PATH):
        print("❌ Embedding file not found! Cannot update.")
        return

    old_data = torch.load(EMBEDDING_PATH, map_location="cpu")
    old_embeddings = old_data['corpus_embeddings']
    
    if len(old_embeddings) != original_count:
        print(f"⚠️ Warning: Embedding count ({len(old_embeddings)}) != JSONL line count ({original_count}).")
        # If mismatch, we can try to trust the order if it's just truncation, but safer to warn.
        # We will assume they are 1-to-1.
    
    # Filter function
    def filter_data(data_list, mask):
        if len(data_list) != len(mask):
             # Handle mismatch case by slicing mask or list
             min_len = min(len(data_list), len(mask))
             data_list = data_list[:min_len]
             mask = mask[:min_len]
             
        if isinstance(data_list, torch.Tensor):
            return data_list[torch.tensor(mask)]
        else:
            return [item for i, item in enumerate(data_list) if mask[i]]

    print("Filtering old embeddings...")
    kept_embeddings = filter_data(old_embeddings, keep_mask)
    kept_titles = filter_data(old_data['all_docs_titles'], keep_mask)
    kept_texts = filter_data(old_data['all_docs_text'], keep_mask)
    kept_topic_ids = filter_data(old_data['all_docs_topic_ids'], keep_mask)
    kept_urls = filter_data(old_data['all_docs_urls'], keep_mask)
    if 'all_docs_roles' in old_data:
        kept_roles = filter_data(old_data['all_docs_roles'], keep_mask)
    else:
        # Fallback if roles not present: assume 'positive'
        # We need to create a list of 'positive' with length of KEPT documents
        # We can use kept_titles length
        kept_roles = ['positive'] * len(kept_titles)
        
    kept_labels = filter_data(old_data['all_docs_labels'], keep_mask)
    kept_clusters = filter_data(old_data['all_docs_clusters'], keep_mask)
    
    # Encode new docs
    if new_docs:
        print(f"Encoding {len(new_docs)} new documents...")
        
        # Find model path
        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        MODELS_DIR = os.path.join(BASE_DIR, "models")
        MODEL_SHORT_NAME = MODEL_NAME.split("/")[-1]
        LOCAL_MODEL_PATH = os.path.join(MODELS_DIR, MODEL_SHORT_NAME)
        
        if os.path.exists(LOCAL_MODEL_PATH):
            model_path = LOCAL_MODEL_PATH
            print(f"Using local model: {model_path}")
        else:
            model_path = MODEL_NAME
            print(f"Using HF model: {model_path}")

        model = SentenceTransformer(model_path, device="cuda:0" if torch.cuda.is_available() else "cpu", trust_remote_code=True)
        
        new_texts_content = [doc['content'] for doc in new_docs]
        new_doc_embeddings = model.encode(new_texts_content, convert_to_tensor=True, show_progress_bar=True)
        
        # Handle NaN if any
        if torch.isnan(new_doc_embeddings).any():
            new_doc_embeddings = torch.nan_to_num(new_doc_embeddings, nan=0.0)

        new_doc_embeddings_cpu = new_doc_embeddings.cpu()
    else:
        new_doc_embeddings_cpu = torch.tensor([])

    # Merge
    print("Merging data...")
    if len(new_doc_embeddings_cpu) > 0:
        final_embeddings = torch.cat([kept_embeddings, new_doc_embeddings_cpu], dim=0)
    else:
        final_embeddings = kept_embeddings
    
    final_titles = kept_titles + [doc['title'] for doc in new_docs]
    final_texts = kept_texts + [doc['content'] for doc in new_docs]
    final_topic_ids = kept_topic_ids + [doc['topic_id'] for doc in new_docs]
    final_urls = kept_urls + [doc['url'] for doc in new_docs]
    final_roles = kept_roles + ['positive'] * len(new_docs) # Default role
    
    # Update labels/clusters lists
    label_to_id = old_data['label_to_id']
    cluster_to_id = old_data['cluster_to_id']
    
    new_labels = []
    new_clusters = []
    
    for doc in new_docs:
        t_name = doc['topic_name']
        c_name = doc['cluster_name']
        
        if t_name not in label_to_id:
            label_to_id[t_name] = len(label_to_id)
        new_labels.append(label_to_id[t_name])
        
        if c_name not in cluster_to_id:
            cluster_to_id[c_name] = len(cluster_to_id)
        new_clusters.append(cluster_to_id[c_name])
        
    final_labels = kept_labels + new_labels
    final_clusters = kept_clusters + new_clusters
    
    # Rebuild indices maps
    print("Rebuilding indices maps...")
    id_to_label = {v: k for k, v in label_to_id.items()}
    id_to_cluster = {v: k for k, v in cluster_to_id.items()}
    unique_labels = sorted(list(label_to_id.keys())) 
    unique_clusters = sorted(list(cluster_to_id.keys()))
    
    NUM_LABELS = len(unique_labels)
    NUM_CLUSTERS = len(unique_clusters)
    
    label_to_indices = {i: [] for i in range(NUM_LABELS)}
    for idx, lbl_id in enumerate(final_labels):
        label_to_indices[lbl_id].append(idx)
        
    cluster_to_indices = {i: [] for i in range(NUM_CLUSTERS)}
    for idx, cls_id in enumerate(final_clusters):
        cluster_to_indices[cls_id].append(idx)
        
    # Recalculate Centroids
    print("Recalculating centroids...")
    cluster_centroids = []
    valid_cluster_ids = sorted(list(cluster_to_indices.keys()))
    
    for c_id in valid_cluster_ids:
        indices = cluster_to_indices[c_id]
        if not indices:
            centroid = torch.zeros(final_embeddings.shape[1], dtype=final_embeddings.dtype)
        else:
            c_emb = final_embeddings[indices]
            centroid = torch.mean(c_emb, dim=0)
        cluster_centroids.append(centroid)
        
    cluster_centroids = torch.stack(cluster_centroids)
    
    # Sim Matrix
    centroids_norm = torch.nn.functional.normalize(cluster_centroids, p=2, dim=1)
    cluster_sim_matrix = torch.mm(centroids_norm, centroids_norm.T)
    
    # Save
    new_save_data = {
        "corpus_embeddings": final_embeddings,
        "all_docs_titles": final_titles,
        "all_docs_text": final_texts,
        "all_docs_topic_ids": final_topic_ids,
        "all_docs_urls": final_urls,
        "all_docs_roles": final_roles,
        "all_docs_labels": final_labels,
        "label_to_indices": label_to_indices,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "unique_labels": unique_labels,
        "all_docs_clusters": final_clusters,
        "cluster_to_indices": cluster_to_indices,
        "cluster_to_id": cluster_to_id,
        "id_to_cluster": id_to_cluster,
        "unique_clusters": unique_clusters,
        "cluster_centroids": cluster_centroids,
        "cluster_sim_matrix": cluster_sim_matrix,
        "model_id": old_data.get('model_id', MODEL_NAME)
    }
    
    torch.save(new_save_data, EMBEDDING_PATH)
    print(f"✅ Successfully updated {EMBEDDING_PATH}!")
    print("Done.")

if __name__ == "__main__":
    main()
