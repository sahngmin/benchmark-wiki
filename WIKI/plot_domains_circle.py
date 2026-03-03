import matplotlib.pyplot as plt
import numpy as np
import json
import os
import random

def plot_core_wiki_sunburst():
    # 1. CORE-WIKI Domains (Clusters)
    domains = {
        "Cluster_0": "Cosmos & Astronomy",
        "Cluster_1": "Earth & Geography",
        "Cluster_2": "Zoology",
        "Cluster_3": "Botany & Mycology",
        "Cluster_4": "Medical Science",
        "Cluster_5": "Human Bio & Psych",
        "Cluster_6": "Ancient History",
        "Cluster_7": "Modern History & Conflict",
        "Cluster_8": "Society & Politics",
        "Cluster_9": "Economy & Business",
        "Cluster_10": "Religion & Philosophy",
        "Cluster_11": "Literature & Language",
        "Cluster_12": "Visual Arts",
        "Cluster_13": "Music & Performance",
        "Cluster_14": "Media & Entertainment",
        "Cluster_15": "Sports",
        "Cluster_16": "Transportation",
        "Cluster_17": "Technology & Engineering",
        "Cluster_18": "Computing & AI",
        "Cluster_19": "Fundamental Science"
    }

    # 2. Load Topics from JSONL
    data_path = "/home/spatial/workspace/benchmark_icml/WIKI/data/dbpedia_style_400topics_v9_cherry.jsonl"
    cluster_topics_map = {k: set() for k in domains.keys()}

    print(f"Loading topics from {data_path}...")
    if os.path.exists(data_path):
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line)
                    c_name = item.get('cluster_name')
                    t_name = item.get('topic_name')
                    if c_name in cluster_topics_map and t_name:
                        cluster_topics_map[c_name].add(t_name)
                except json.JSONDecodeError:
                    continue
    else:
        print(f"Warning: Data file not found at {data_path}. Using placeholders.")

    # 3. Sample 5 Topics per Domain
    topics = {}
    random.seed(42)  # For reproducibility
    
    for c_key, t_set in cluster_topics_map.items():
        t_list = sorted(list(t_set))
        if len(t_list) >= 5:
            # Sample 5 topics
            sampled = random.sample(t_list, 5)
        else:
            # Use all if less than 5 (or fill with placeholders if empty)
            sampled = t_list
            
        # If no topics found (e.g. file missing), use fallback
        if not sampled:
            base_name = domains[c_key].split('&')[0].strip()
            sampled = [f"{base_name} {i}" for i in range(1, 6)]
            
        # Clean up topic names (replace underscores)
        sampled = [t.replace('_', ' ') for t in sampled]
        topics[c_key] = sampled

    # 4. Visualization Settings
    n_domains = len(domains)
    # ICML 스타일의 깔끔한 색상 팔레트 (Tab20)
    cmap = plt.get_cmap("tab20")
    domain_colors = [cmap(i % 20) for i in range(n_domains)]

    fig, ax = plt.subplots(figsize=(20, 20), subplot_kw={'projection': 'polar'})
    ax.axis('off')

    # Ring Parameters
    width_ring1 = 0.3  # 도메인 링 두께
    width_ring2 = 0.2  # 토픽 링 두께
    start_radius = 0.4 # 중앙 빈 공간 크기

    # 5. Plotting Loop
    for i, (d_key, d_name) in enumerate(domains.items()):
        d_topics = topics[d_key]
        n_sub = len(d_topics)
        
        # 각 도메인이 차지할 각도 (2pi / 20)
        d_angle_width = (2 * np.pi) / n_domains
        theta_start = i * d_angle_width
        theta_end = (i + 1) * d_angle_width
        theta_mid = (theta_start + theta_end) / 2
        
        # --- Inner Ring: Domains ---
        color = domain_colors[i]
        ax.bar(x=theta_mid, height=width_ring1, width=d_angle_width, bottom=start_radius,
               color=color, edgecolor='white', linewidth=2)
        
        # Domain Label Tuning (가독성 확보를 위한 회전 및 줄바꿈)
        rot = np.degrees(theta_mid)
        if 90 < rot < 270:
            rot += 180
        
        label_text = d_name.replace(" & ", "\n& ") # 긴 이름 줄바꿈
        ax.text(theta_mid, start_radius + width_ring1/2, label_text, 
                ha='center', va='center', rotation=rot, fontsize=17, fontweight='bold', color='black')
        
        # --- Outer Ring: Topics ---
        topic_angle_width = d_angle_width / n_sub
        
        for j, t_name in enumerate(d_topics):
            t_theta_start = theta_start + j * topic_angle_width
            t_theta_mid = t_theta_start + topic_angle_width / 2
            
            # 토픽 색상은 도메인 색상보다 약간 연하게 처리하여 계층감 부여
            t_color = tuple(c * 0.85 + 0.15 for c in color[:3]) + (1.0,)
            
            ax.bar(x=t_theta_mid, height=width_ring2, width=topic_angle_width, 
                   bottom=start_radius + width_ring1,
                   color=t_color, edgecolor='white', linewidth=1)
            
            # Topic Label (너무 작으면 생략 가능, 여기서는 예시로 표기)
            t_rot = np.degrees(t_theta_mid)
            if 90 < t_rot < 270:
                t_rot += 180
            
            ax.text(t_theta_mid, start_radius + width_ring1 + width_ring2/2, t_name,
                    ha='center', va='center', rotation=t_rot, fontsize=10, color='black', alpha=0.8)

    # plt.title("CORE-WIKI Benchmark Taxonomy", fontsize=28, pad=40, fontweight='bold')
    plt.tight_layout()
    
    # PDF로 저장 (Vector Graphic)
    output_file = "CORE_WIKI_Taxonomy.pdf"
    plt.savefig(output_file, format='pdf', bbox_inches='tight')
    print(f"Taxonomy plot saved to {output_file}")
    # plt.show() # 서버 환경 등에서는 show() 생략 가능

if __name__ == "__main__":
    plot_core_wiki_sunburst()