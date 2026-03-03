import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

# Settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Assumes the script is in WIKI/, so we look into the results folder
RESULTS_DIR = os.path.join(BASE_DIR, "results_experiments_Qwen3-Embedding-0.6B_v9_incremental_3levels")
INPUT_FILE = os.path.join(RESULTS_DIR, "experiment_results_raw.json")
OUTPUT_PLOT = os.path.join(RESULTS_DIR, "relatedness_vs_recall_trends.png")

def load_data(filepath):
    print(f"Loading data from {filepath}...")
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def calc_strict_recall(gt_ranks, k=20):
    # Check if all ground truth documents are ranked within top k (1-based rank)
    if not gt_ranks:
        return 0
    return 1 if all(0 < r <= k for r in gt_ranks) else 0

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: File not found at {INPUT_FILE}")
        return

    data = load_data(INPUT_FILE)
    
    # Process data
    records = []
    print("Processing results...")
    for entry in tqdm(data):
        n = entry.get("n")
        if n is None or n < 2 or n > 7:
            continue
            
        relatedness = entry.get("relatedness", 0)
        gt_ranks = entry.get("gt_ranks", [])
        
        recall = calc_strict_recall(gt_ranks, k=20)
        
        records.append({
            "n": n,
            "relatedness": relatedness,
            "recall": recall
        })
    
    df = pd.DataFrame(records)
    
    if df.empty:
        print("No valid data found for N=2..7")
        return

    print(f"Total records processed: {len(df)}")
    
    # [검증] 데이터 통계 출력
    print("\n=== Relatedness Statistics ===")
    print(df["relatedness"].describe())
    print("-" * 30)
    
    # Plotting
    plt.figure(figsize=(12, 8))
    sns.set_style("whitegrid")
    
    # Define colors for N=2 to N=7
    palette = sns.color_palette("viridis", n_colors=6)
    
    # Strategy: Bin relatedness using Quantile Binning (Equal-Frequency Bins)
    # 각 구간에 샘플 수가 동일하게 들어가도록 구간을 나눔
    NUM_BINS = 10
    
    # pandas qcut을 사용하여 분위수 기반 binning
    # duplicates='drop'은 값이 겹쳐서 bin 경계가 동일해질 경우 처리
    df["rel_bin_quantile"] = pd.qcut(df["relatedness"], q=NUM_BINS, duplicates='drop')
    
    # [검증] Bin 별 통계 출력
    print("\n=== Bin Statistics ===")
    bin_stats = df.groupby("rel_bin_quantile")["relatedness"].agg(['min', 'max', 'mean', 'count'])
    print(bin_stats)
    print("-" * 30)
    
    # 각 bin의 대푯값(중앙값 또는 평균) 계산 -> x축 좌표용
    # User Request: X축을 수치 대신 Rank(Low -> High)로 표기
    # bin_rank: 0 ~ 9
    df["bin_rank"] = df["rel_bin_quantile"].cat.codes
    
    # 1-based rank for plotting (1..10)
    df["bin_rank_plot"] = df["bin_rank"] + 1
    
    print("Generating plot...")
    
    sns.lineplot(
        data=df,
        x="bin_rank_plot", 
        y="recall", 
        hue="n", 
        palette=palette,
        marker="o",
        dashes=False,
        err_style="band", 
        ci=None 
    )
    
    plt.title("Recall@20 vs Relatedness Level (10 Bins)", fontsize=16)
    plt.xlabel("Relatedness Level (Decile)", fontsize=14)
    plt.ylabel("Strict Recall@20", fontsize=14)
    plt.legend(title="N (Docs)", loc="upper left")
    
    # X축 설정: 1부터 10까지 정수 틱 표시
    plt.xticks(range(1, 11))
    plt.xlim(0.5, 10.5)
    
    # <- Low / High -> Annotation
    ax = plt.gca()
    
    # X축 아래에 화살표와 텍스트 추가
    # transform=ax.transAxes를 사용하여 축 기준 좌표계(0~1) 사용
    
    # 화살표 (양쪽 화살표 <->)
    # y 위치는 축 아래쪽 (-0.12 정도)
    ax.annotate('', xy=(0.02, -0.09), xytext=(0.98, -0.09),
                xycoords='axes fraction', textcoords='axes fraction',
                arrowprops=dict(arrowstyle="<->", color='black', lw=1.5))
    
    # 텍스트 (Low / High)
    ax.text(0.02, -0.13, "Low Relatedness", transform=ax.transAxes, ha='left', va='top', fontsize=12, fontweight='bold')
    ax.text(0.98, -0.13, "High Relatedness", transform=ax.transAxes, ha='right', va='top', fontsize=12, fontweight='bold')
    
    # 원래 레이블 위치 조정 (겹치지 않게)
    ax.xaxis.labelpad = 35 
    
    plt.ylim(-0.05, 1.05)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT)
    print(f"Plot saved to {OUTPUT_PLOT}")

if __name__ == "__main__":
    main()

