import matplotlib.pyplot as plt
import numpy as np
import sys
import os
import json
import random

def generate_dense_data():
    target_cluster = "Cluster_5"  # 클러스터ID를 먼저 정의

    # topic_cluster_mapping.json에서 domain_name 자동완성
    mapping_path = os.path.join(os.path.dirname(__file__), "data", "topic_cluster_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path, "r", encoding="utf-8") as f:
            cluster_mapping = json.load(f)
        domain_name = cluster_mapping.get(target_cluster, target_cluster)
    else:
        print(f"Warning: topic_cluster_mapping.json not found at {mapping_path}. Using cluster id as domain name.")
        domain_name = target_cluster
    
    data_path = "/home/spatial/workspace/benchmark_icml/WIKI/data/dbpedia_style_400topics_v9_cherry.jsonl"
    
    # Dictionary to store titles by topic
    topic_titles = {}
    
    print(f"Loading data from {data_path}...")
    if os.path.exists(data_path):
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line)
                    c_name = item.get('cluster_name')
                    
                    # Filter for specific domain
                    if c_name == target_cluster:
                        t_name = item.get('topic_name')
                        title = item.get('title')
                        
                        if t_name and title:
                            # Initialize list if topic not seen
                            if t_name not in topic_titles:
                                topic_titles[t_name] = []
                            topic_titles[t_name].append(title)
                            
                except json.JSONDecodeError:
                    continue
    else:
        print(f"Error: Data file not found at {data_path}")
        return domain_name, {}

    # Process data: select 5 titles per topic
    final_data = {}
    
    # Sort topics to be consistent
    sorted_topics = sorted(topic_titles.keys())
    
    for t_name in sorted_topics:
        titles = topic_titles[t_name]
        
        # Deduplicate titles just in case
        titles = sorted(list(set(titles)))
        
        # Sample 5 titles
        if len(titles) > 5:
            # Use random sampling for variety, or deterministic for consistency?
            # Let's use deterministic slicing for now to be stable, or random with seed.
            # User asked to "read title and match", implying getting actual data.
            # Random shuffle with seed is good.
            random.seed(42)
            selected_titles = random.sample(titles, 5)
        else:
            selected_titles = titles
            
        # Clean up topic name for display
        display_topic_name = t_name.replace("_", " ")
        final_data[display_topic_name] = selected_titles
            
    return domain_name, final_data

def plot_semantic_constellation(domain_name, data):
    # Setup Canvas
    fig, ax = plt.subplots(figsize=(24, 24), subplot_kw={'projection': 'polar'}) # Increased size for better readability
    ax.axis('off') # Hide axis
    
    # Configuration
    topics = list(data.keys())
    n_topics = len(topics)
    
    if n_topics == 0:
        print("No data found for plotting.")
        return

    # Coordinates Logic
    # 1. Topics (Inner Circle)
    # 2. Keywords (Outer Fan)
    
    # Radius
    r_center = 0.0
    r_topic = 4.0
    r_keyword = 8.0
    r_label_offset = 0.5
    
    # Colors (ICML style blue-ish theme)
    c_center = '#003366'
    c_topic = '#4C72B0'
    c_keyword = '#8DA0CB'
    c_edge = '#DDDDDD'
    
    # Draw Center (Domain)
    ax.text(0, 0, domain_name.replace(" ", "\n"), ha='center', va='center', 
            fontsize=28, fontweight='bold', color=c_center)
    
    # Iterate Topics
    theta_step = 2 * np.pi / n_topics
    
    for i, topic in enumerate(topics):
        keywords = data[topic]
        n_kws = len(keywords)
        
        # Topic Angle
        theta_topic = i * theta_step
        
        # Draw Edge: Center -> Topic
        ax.plot([0, theta_topic], [r_center + 1.5, r_topic], color=c_edge, linewidth=1.5, alpha=0.5)
        
        # Draw Topic Node
        ax.plot(theta_topic, r_topic, 'o', color=c_topic, markersize=15, zorder=10)
        
        # Topic Label (Rotate to be readable)
        rot_t = np.degrees(theta_topic)
        
        # Adjust label rotation logic
        if 90 < rot_t < 270:
            rot_t += 180
            
        # Draw Topic Label explicitly
        # Place it slightly inward/outward depending on space, here outward
        ax.text(theta_topic, r_topic + 0.6, topic, ha='center', va='center', 
                rotation=rot_t, fontsize=12, fontweight='bold', color=c_center)

        # Iterate Keywords (Fan out)
        # Spread keywords within a wedge around the topic angle
        # Wedge width = theta_step * 0.8 (leave gap between topics)
        wedge_width = theta_step * 0.9 # Slightly wider
        if n_kws > 1:
            kw_step = wedge_width / (n_kws - 1)
            kw_start_angle = theta_topic - (wedge_width / 2)
        else:
            kw_step = 0
            kw_start_angle = theta_topic
        
        for j, kw in enumerate(keywords):
            if n_kws > 1:
                theta_kw = kw_start_angle + j * kw_step
            else:
                theta_kw = theta_topic
            
            # Draw Edge: Topic -> Keyword
            ax.plot([theta_topic, theta_kw], [r_topic, r_keyword], color=c_edge, linewidth=0.8, alpha=0.5)
            
            # Draw Keyword Node (Small dot)
            ax.plot(theta_kw, r_keyword, 'o', color=c_keyword, markersize=6, zorder=10)
            
            # Keyword Label
            rot_kw = np.degrees(theta_kw)
            
            # Readability Logic:
            # Right hemisphere (270~90 or -90~90): Read Left-to-Right
            # Left hemisphere (90~270): Read Right-to-Left (Flip)
            
            # Normalize angle to 0-360
            norm_rot = rot_kw % 360
            
            if 90 < norm_rot < 270:
                rot_kw += 180
                ha_kw = 'right'
                va_kw = 'center'
                text_r = r_keyword + r_label_offset
            else:
                ha_kw = 'left'
                va_kw = 'center'
                text_r = r_keyword + r_label_offset
                
            ax.text(theta_kw, text_r, kw, ha=ha_kw, va=va_kw, rotation=rot_kw, 
                    fontsize=9, color='#555555', fontfamily='sans-serif')

    plt.tight_layout()
    plt.savefig("figure_semantic_constellation.pdf", format='pdf', bbox_inches='tight')
    print("Semantic Constellation figure saved to figure_semantic_constellation.pdf")

if __name__ == "__main__":
    domain_name, data = generate_dense_data()
    plot_semantic_constellation(domain_name, data)