import json
import os
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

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
OUTPUT_PLOT_PREFIX = os.path.join(RESULTS_DIR, "combined_relatedness_vs_recall")

# 모델 이름 매핑 및 색상 설정 (Graph 2: Warmer, distinct tones - 완전히 다른 색상 팔레트)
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
    # DCG
    dcg = 0.0
    for rank in gt_ranks:
        if 0 < rank <= k:
            dcg += 1.0 / np.log2(rank + 1)
            
    # IDCG
    idcg = 0.0
    for i in range(1, min(n, k) + 1):
        idcg += 1.0 / np.log2(i + 1)
        
    return dcg / idcg if idcg > 0 else 0.0

def load_data(results_dir, k=20):
    all_data = []
    
    if not os.path.exists(results_dir):
        print(f"Directory not found: {results_dir}")
        return pd.DataFrame()

    print(f"Loading data from {results_dir}...")
    
    for folder_name in os.listdir(results_dir):
        folder_path = os.path.join(results_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
            
        model_key = get_model_key(folder_name)
        if not model_key:
            continue
            
        raw_results_file = os.path.join(folder_path, "experiment_results_raw.json")
        if not os.path.exists(raw_results_file):
            continue
            
        print(f" -> Processing {model_key}...")
        try:
            with open(raw_results_file, "r", encoding="utf-8") as f:
                results = json.load(f)
                
            for entry in results:
                n = entry.get("n")
                if n is None: continue
                # N=1은 relatedness가 항상 1.0이므로 의미 있는 비교가 어려울 수 있음
                # 하지만 전체 경향을 보기 위해 포함하거나 제외할 수 있음
                # 여기서는 쿼리 조합 복잡도에 따른 relatedness 영향이므로 N >= 2만 고려하는 것이 일반적
                if n < 2 or n > 20:
                    continue
                    
                relatedness = entry.get("relatedness", 0)
                gt_ranks = entry.get("gt_ranks", [])
                
                # Use NDCG instead of Recall
                ndcg = calc_ndcg(gt_ranks, n, k)
                
                all_data.append({
                    "model": model_key,
                    "n": n,
                    "relatedness": relatedness,
                    "ndcg": ndcg
                })
                
        except Exception as e:
            print(f"Error loading {raw_results_file}: {e}")
            
    return pd.DataFrame(all_data)

def plot_relatedness_vs_ndcg(df, k=20):
    # Quantile Binning (10 bins)
    NUM_BINS = 10
    
    # 모델별로 Binning을 따로 해야 하는가? 아니면 전체 데이터 기준으로 해야 하는가?
    # -> Relatedness 값의 분포가 모델별로 (embedding space별로) 다를 수 있음.
    # 따라서 모델별로 각각 Binning을 수행하여 Rank(Decile)를 매기는 것이 공정한 비교.
    # (High Relatedness의 정의가 모델마다 절대값이 다를 수 있으므로)
    
    df_processed = df.copy()
    df_processed["bin_rank"] = 0
    
    print("Applying Quantile Binning per model...")
    for model in df["model"].unique():
        mask = df["model"] == model
        subset = df.loc[mask].copy()
        
        # qcut으로 10등분 (0~9)
        try:
            subset["bin_quantile"] = pd.qcut(subset["relatedness"], q=NUM_BINS, labels=False, duplicates='drop')
            # 1-based rank (1~10)
            df_processed.loc[mask, "bin_rank"] = subset["bin_quantile"] + 1
        except ValueError as e:
            print(f"Warning: Binning failed for model {model}. {e}")
            
    # Aggregate data for plotting (Mean NDCG per Model per Bin)
    # N은 Hue로 구분하지 않고 통합하여 Relatedness 자체의 영향력을 보거나,
    # 또는 N값은 평균내어 "전반적인 Relatedness Sensitivity"를 비교.
    # 요청 사항: "N=2,3,4,5,6,7인 경우 모두 나눠서 plot 해야지?"
    
    # Iterate over N values
    N_VALUES = sorted(df_processed["n"].unique())
    # Filter N=1 if present (usually we ignore N=1 for relatedness trends as relatedness is 1.0)
    N_VALUES = [n for n in N_VALUES if n >= 2]
    
    # 1. Plot for each N separately
    for n in N_VALUES:
        print(f"Plotting for N={n}...")
        
        # Filter for specific N
        df_n = df_processed[df_processed["n"] == n].copy()
        
        # Aggregate data for plotting (Mean NDCG per Model per Bin)
        agg_df = df_n.groupby(["model", "bin_rank"])["ndcg"].mean().reset_index()
        
        # 정렬 (모델 Order 기준)
        agg_df["model_order"] = agg_df["model"].map(lambda x: MODEL_CONFIG.get(x, {}).get("order", 99))
        agg_df = agg_df.sort_values(by=["model_order", "bin_rank"])
        
        fig, ax = plt.subplots(figsize=(7, 5))  # 1:1 Aspect Ratio
        
        # Plot Lines per Model
        models = sorted(df_n["model"].unique(), key=lambda x: MODEL_CONFIG.get(x, {}).get("order", 99))
        
        # Custom Legend Handles
        from matplotlib.lines import Line2D
        legend_handles = []
        
        for model in models:
            config = MODEL_CONFIG.get(model, {})
            subset = agg_df[agg_df["model"] == model]
            
            # Ensure bin_rank is sorted for plotting
            subset = subset.sort_values("bin_rank")
            
            # Check if subset is empty or missing bins (could happen for small N if bins are weird)
            if subset.empty:
                continue
                
            ax.plot(subset["bin_rank"], subset["ndcg"],
                    marker='o', markersize=6.5,
                    linestyle='-', linewidth=1.8,
                    color=config.get("color", "gray"),
                    markeredgecolor='white',
                    markeredgewidth=0.8,
                    label=config.get("label", model),
                    zorder=3)
                    
            legend_handles.append(Line2D([0], [0], 
                                         color=config.get("color", "gray"), 
                                         lw=1.5, 
                                         label=config.get("label", model)))
        
        # Axes Labels
        ax.set_ylabel(f"NDCG @ {k}", fontsize=14, fontweight='normal', labelpad=8)
        
        # X Axis Ticks (1~10)
        ax.set_xticks(range(1, 11))
        ax.set_xticklabels([])
        ax.set_xlim(0.5, 10.5)
        if n == 8:
            ax.set_ylim(-0.05, 0.9)
        else:
            ax.set_ylim(-0.05, 1.05) # NDCG is 0~1
        
        # Title (IEEE 저널에서는 보통 title 제거하거나 caption으로 대체)
        # ax.set_title(f"Impact of Relatedness on NDCG (N={n}, R@{k})", fontsize=12, fontweight='normal', pad=12)
        
        # Annotation
        ax.annotate('', xy=(0.02, -0.03), xytext=(0.98, -0.03),
                    xycoords='axes fraction', textcoords='axes fraction',
                    arrowprops=dict(arrowstyle="<->", color='black', lw=1.2))
        
        ax.text(0.02, -0.05, "Low Relatedness", transform=ax.transAxes, ha='left', va='top', fontsize=14, fontweight='normal')
        ax.text(0.98, -0.05, "High Relatedness", transform=ax.transAxes, ha='right', va='top', fontsize=14, fontweight='normal')
            
        # Legend
        ax.legend(handles=legend_handles, loc='upper right', bbox_to_anchor=(1.03, 0.375), fontsize=13.5, frameon=True, framealpha=0.95, 
                 edgecolor='black', fancybox=False, shadow=False, borderpad=0.5)
        
        # Grid & Spines
        ax.grid(True, linestyle='-', alpha=0.4, color='gray', linewidth=0.6)
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)

        # Save
        output_path = f"{OUTPUT_PLOT_PREFIX}_N{n}_NDCG{k}.pdf"
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight', format='pdf',
                   facecolor='white', edgecolor='none')
        print(f"Plot saved to {output_path}")
        plt.close()

    # 2. Combined Plot for N=3, 4, 6
    SELECTED_N = [3, 4, 6]
    print(f"Plotting Combined for N={SELECTED_N}...")
    
    # N Styles Configuration
    N_STYLES = {
        3: {"marker": "o", "linestyle": "-", "label": "N=3", "linewidth": 1.5},
        4: {"marker": "^", "linestyle": "--", "label": "N=4", "linewidth": 1.5, "markersize": 9},
        6: {"marker": "s", "linestyle": ":", "label": "N=6", "linewidth": 1.5}
    }
    
    # Filter data for selected N
    df_combined = df_processed[df_processed["n"].isin(SELECTED_N)].copy()
    
    # Aggregate
    agg_df_combined = df_combined.groupby(["model", "n", "bin_rank"])["ndcg"].mean().reset_index()
    
    fig, ax = plt.subplots(figsize=(7, 5))  # 1:1 Aspect Ratio
    
    models = sorted(df_combined["model"].unique(), key=lambda x: MODEL_CONFIG.get(x, {}).get("order", 99))
    
    # Legend Handles
    legend_handles = []
    
    # Add Model Colors to Legend (Group 1)
    # legend_handles.append(Line2D([0], [0], color='white', label=r'$\bf{Models}$')) # Header
    for model in models:
        config = MODEL_CONFIG.get(model, {})
        legend_handles.append(Line2D([0], [0], color=config.get("color", "gray"), lw=1.5, label=config.get("label", model)))
        
    # Add Spacer
    legend_handles.append(Line2D([0], [0], color='white', label=' '))
    
    # Add N Styles to Legend (Group 2)
    # legend_handles.append(Line2D([0], [0], color='white', label=r'$\bf{N\ Values}$')) # Header
    for n in SELECTED_N:
        style = N_STYLES[n]
        legend_handles.append(Line2D([0], [0], color='black', lw=style.get("linewidth", 1.5), 
                                     marker=style["marker"], linestyle=style["linestyle"], 
                                     markersize=6, label=style["label"]))

    for model in models:
        config = MODEL_CONFIG.get(model, {})
        for n in SELECTED_N:
            subset = agg_df_combined[(agg_df_combined["model"] == model) & (agg_df_combined["n"] == n)]
            subset = subset.sort_values("bin_rank")
            
            if subset.empty:
                continue
                
            style = N_STYLES[n]
            
            ax.plot(subset["bin_rank"], subset["ndcg"],
                    marker=style["marker"], 
                    markersize=style.get("markersize", 6),
                    linestyle=style["linestyle"], 
                    linewidth=style.get("linewidth", 1.2),
                    color=config.get("color", "gray"),
                    markeredgecolor='white',
                    markeredgewidth=0.8,
                    label='_nolegend_',  # Handled by custom legend
                    zorder=3)

    # Axes Labels
    ax.set_ylabel(f"NDCG @ {k}", fontsize=14, fontweight='normal', labelpad=8)
    
    # X Axis Ticks (1~10)
    ax.set_xticks(range(1, 11))
    ax.set_xticklabels([])
    ax.tick_params(axis='y', labelsize=12) # Y-axis tick label font size
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(-0.05, 1.05)
    
    # Title (IEEE 저널에서는 보통 title 제거하거나 caption으로 대체)
    # ax.set_title(f"Impact of Relatedness on NDCG (Combined N={SELECTED_N}, R@{k})", fontsize=12, fontweight='normal', pad=12)
    
    # Annotation
    ax.annotate('', xy=(0.02, -0.03), xytext=(0.98, -0.03),
                xycoords='axes fraction', textcoords='axes fraction',
                arrowprops=dict(arrowstyle="<->", color='black', lw=1.2))
    
    ax.text(0.02, -0.05, "Low Relatedness", transform=ax.transAxes, ha='left', va='top', fontsize=14, fontweight='normal')
    ax.text(0.98, -0.05, "High Relatedness", transform=ax.transAxes, ha='right', va='top', fontsize=14, fontweight='normal')
    
    # Legend (2 Columns)
    ax.legend(handles=legend_handles, loc='upper right', bbox_to_anchor=(0.75, 1.05), ncol=2, fontsize=12, frameon=True, 
             framealpha=0.95, edgecolor='black', fancybox=False, shadow=False, 
             borderpad=0.5, columnspacing=1.0)
    
    # Grid & Spines
    ax.grid(True, linestyle='-', alpha=0.4, color='gray', linewidth=0.6)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    
    # Save
    output_path = f"{OUTPUT_PLOT_PREFIX}_Combined_N346_NDCG{k}.pdf"
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', format='pdf',
               facecolor='white', edgecolor='none')
    print(f"Combined Plot saved to {output_path}")
    plt.close()

if __name__ == "__main__":
    K_VALUES = [20] # Default K=20, can add [10, 50] if needed
    
    for k in K_VALUES:
        print(f"Analyzing for K={k}...")
        df = load_data(RESULTS_DIR, k=k)
        
        if df.empty:
            print("No data found!")
        else:
            print(f"Total records: {len(df)}")
            plot_relatedness_vs_ndcg(df, k=k)

