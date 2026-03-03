import json
import os
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import seaborn as sns

matplotlib.use('Agg')

# Seaborn Style 적용
sns.set_theme(style='whitegrid', context='paper', font='sans-serif', font_scale=1.2)

# 추가 커스텀 설정
plt.rcParams.update({
    'lines.linewidth': 1.2,
    'lines.markersize': 5,
    'axes.linewidth': 1.0,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.format': 'pdf',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'legend.frameon': True,
    'legend.edgecolor': 'black',
    'legend.framealpha': 0.95
})

# 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "RESULTS_with_HARDNEGATIVE")
# RESULTS_DIR = os.path.join(BASE_DIR, "RESULTS_with_ONLYPOSITIVE")
# OUTPUT_FILE will be dynamic based on K

# 모델 이름 매핑 및 색상 설정 (Graph 1: Cooler, deeper tones)
MODEL_CONFIG = {
    "Qwen3-Embedding-4B": {
        "label": "Qwen3 Embed",
        "color": "#0066CC", # Blue
        "order": 1
    },
    "snowflake-arctic-embed-l": {
        "label": "Snowflake Arctic L",
        "color": "#009966", # Green
        "order": 2
    },
    "e5-mistral-7b-instruct": {
        "label": "E5-Mistral-7B",
        "color": "#FF6600", # Bright Orange
        "order": 3
    },
    "embeddinggemma-300m": {
        "label": "Gemma Embed",
        "color": "#663399", # Purple
        "order": 4
    },
    "llama-embed-nemotron-8b": {
        "label": "Llama-Nemotron-8B",
        "color": "#CC0000", # Red
        "order": 5
    },
    "GritLM-7B": {
        "label": "GritLM-7B",
        "color": "#008B8B", # Teal
        "order": 6
    },
    "promptriever-llama3.1-8b-instruct-v1": {
        "label": "Promptriever-8B",
        "color": "#B8860B", # Dark Goldenrod
        "order": 7
    }
}

def get_model_key(folder_name):
    for key in MODEL_CONFIG.keys():
        if key in folder_name:
            return key
    return None

def calc_ndcg(gt_ranks, n, k):
    # DCG Calculation
    dcg = 0.0
    for rank in gt_ranks:
        # Check if rank is valid and within k
        if 0 < rank <= k:
            dcg += 1.0 / np.log2(rank + 1)
            
    # IDCG Calculation
    # Ideal case: the n relevant documents are at ranks 1, 2, ..., n
    # We only care up to k or n, whichever is smaller
    idcg = 0.0
    for i in range(1, min(n, k) + 1):
        idcg += 1.0 / np.log2(i + 1)
        
    return dcg / idcg if idcg > 0 else 0.0

def calc_avg_ndcg(results, k):
    total_ndcg = 0.0
    count = 0
    for r in results:
        gt_ranks = r.get('gt_ranks', [])
        n = r.get('n', len(gt_ranks))
        total_ndcg += calc_ndcg(gt_ranks, n, k)
        count += 1
    return total_ndcg / count if count > 0 else 0

def load_and_calculate_metrics(results_dir, k_values=[20]):
    data = {}
    if not os.path.exists(results_dir):
        print(f"Directory not found: {results_dir}")
        return data

    for folder_name in os.listdir(results_dir):
        folder_path = os.path.join(results_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
            
        model_key = get_model_key(folder_name)
        if not model_key:
            continue
        
        raw_results_file = os.path.join(folder_path, "experiment_results_raw.json")
        if not os.path.exists(raw_results_file):
            print(f"Raw results not found for {model_key}")
            continue
            
        print(f"Loading raw results for {model_key}...")
        try:
            with open(raw_results_file, "r", encoding="utf-8") as f:
                results = json.load(f)
        except Exception as e:
            print(f"Error loading {raw_results_file}: {e}")
            continue
        
        # Initialize model entry if not exists
        if model_key not in data:
            data[model_key] = {}
        
        # Group results by N
        results_by_n = {}
        for r in results:
            n = r.get('n')
            if n is None: continue
            if n not in results_by_n:
                results_by_n[n] = []
            results_by_n[n].append(r)
            
        for k in k_values:
            k_metrics = {}
            for n, n_results in results_by_n.items():
                intra_t = [r for r in n_results if r.get('type') == 'intra_topic']
                inter_t = [r for r in n_results if r.get('type') == 'inter_topic']
                inter_c = [r for r in n_results if r.get('type') == 'inter_cluster']
                
                k_metrics[f"intra_topic_N={n}_NDCG@{k}"] = calc_avg_ndcg(intra_t, k)
                k_metrics[f"inter_topic_N={n}_NDCG@{k}"] = calc_avg_ndcg(inter_t, k)
                k_metrics[f"inter_cluster_N={n}_NDCG@{k}"] = calc_avg_ndcg(inter_c, k)
            
            # Merge into existing data
            if k not in data[model_key]:
                data[model_key][k] = {}
            data[model_key][k].update(k_metrics)
            
    return data

def plot_combined_results(data, k=20):
    # 3 Subplots: Intra-topic, Inter-topic, Inter-cluster
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    
    # Types configuration
    types = [
        ("intra_topic", "Intra-topic"),
        ("inter_topic", "Inter-topic"),
        ("inter_cluster", "Inter-domain")
    ]
    
    # N Value Range
    # Collect all N present in data
    all_n = set()
    for model_key in data:
        for k_val in data[model_key]:
            for metric_key in data[model_key][k_val]:
                if "_N=" in metric_key:
                    try:
                        n_val = int(metric_key.split("_N=")[1].split("_")[0])
                        all_n.add(n_val)
                    except:
                        pass
    if not all_n:
        n_values = range(2, 8)
    else:
        n_values = sorted(list(all_n))
        n_values = [n for n in n_values if n >= 2] # Filter just in case
    
    # Sort Models
    sorted_models = sorted(data.keys(), key=lambda k: MODEL_CONFIG[k]["order"])
    
    # Plot for each Type
    for i, (type_key, type_label) in enumerate(types):
        ax = axes[i]
        
        # Plot lines for each model
        for model_key in sorted_models:
            metrics = data[model_key][k] # Get metrics for K=20
            config = MODEL_CONFIG[model_key]
            
            scores = []
            for n in n_values:
                score = metrics.get(f"{type_key}_N={n}_NDCG@{k}", 0)
                scores.append(score)
            
            ax.plot(n_values, scores, 
                    marker='o', markersize=6, 
                    linestyle='-', linewidth=2.0,
                    color=config["color"], 
                    markeredgecolor='white',
                    markeredgewidth=1.0,
                    label=config['label'], # Label for common legend
                    zorder=3)
        
        # Subplot Settings
        # ax.set_title(f"{type_label}", fontsize=16, fontweight='bold', pad=12) # Title removed as requested to use legend
        ax.set_xlabel('The number of atomic intents (n)', fontsize=17, fontweight='normal', labelpad=10)
        if i == 0:
            ax.set_ylabel(f'NDCG @ {k}', fontsize=16, fontweight='normal', labelpad=10)
        
        ax.set_xticks(n_values)
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.set_ylim(-0.05, 1.0)
        
        # Grid & Spines
        ax.grid(True, linestyle='-', alpha=0.4, color='gray', linewidth=0.6)
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)
        
        # In-plot Legend (Lower Right) for the Type
        from matplotlib.offsetbox import AnchoredText
        at = AnchoredText(type_label, prop=dict(size=16, fontweight='bold'), frameon=True, loc='upper right', bbox_to_anchor=(0.95, 0.97), bbox_transform=ax.transAxes)
        at.patch.set_boxstyle("round,pad=0.3,rounding_size=0.2")
        at.patch.set_edgecolor("black")
        at.patch.set_alpha(0.9)
        ax.add_artist(at)
    
    # Common Legend for Models (Bottom)
    from matplotlib.lines import Line2D
    legend_handles = []
    for model_key in sorted_models:
        config = MODEL_CONFIG[model_key]
        legend_handles.append(Line2D([0], [0], color=config["color"], lw=2.0, marker='o', markersize=8, label=config['label']))

    fig.legend(handles=legend_handles, loc='lower center', 
               bbox_to_anchor=(0.5, -0.07),
               ncol=len(sorted_models), 
               fontsize=16, 
               frameon=True, framealpha=0.95, edgecolor='black', 
               fancybox=False, shadow=False, borderpad=0.6, columnspacing=2.0)

    output_path = os.path.join(RESULTS_DIR, f"combined_results_types_NDCG{k}.pdf")
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.20) # Space for legend
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', format='pdf', 
                facecolor='white', edgecolor='none')
    print(f"Combined Graph saved to {output_path}")
    plt.close()

if __name__ == "__main__":
    K_TARGET = 20
    print(f"Loading raw results from {RESULTS_DIR} and calculating NDCG@{K_TARGET}...")
    
    # Load raw data and calculate all metrics once
    data = load_and_calculate_metrics(RESULTS_DIR, [K_TARGET])
    
    if not data:
        print("No data found!")
    else:
        print(f"Found data for models: {list(data.keys())}")
        # 통합 그래프 그리기
        plot_combined_results(data, k=K_TARGET)
