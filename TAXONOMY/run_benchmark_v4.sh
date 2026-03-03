#!/bin/bash
# =============================================================================
# Topological RAG Benchmark Generator v4 - Execution Script
# =============================================================================
# Run this script to generate benchmarks optimized for monotonic score decrease

set -e

# Configuration
ROOT_TOPICS=("Science" "Mathematics" "Physics" "Biology" "Chemistry")
DEPTH=4
BRANCH=3

echo "======================================"
echo "Topological RAG Benchmark Generator v4"
echo "======================================"

# Run for each root topic
for topic in "${ROOT_TOPICS[@]}"; do
    output_dir="v4_benchmark_${topic,,}_d${DEPTH}b${BRANCH}"
    
    echo ""
    echo ">>> Generating: $topic -> $output_dir"
    echo ""
    
    python generate_doc_w2_v4.py \
        --root_node "$topic" \
        --max_depth $DEPTH \
        --branch $BRANCH \
        --output_dir "$output_dir"
    
    echo ""
    echo ">>> Evaluating: $output_dir"
    echo ""
    
    # Run analysis if docs.json exists
    if [ -f "$output_dir/docs.json" ]; then
        python w2_query_combination_plot.py \
            --input_path "$output_dir/docs.json" \
            --output_path "topo_rag_distance_analysis.png"
    fi
    
    echo ">>> Completed: $topic"
    echo "--------------------------------------"
done

echo ""
echo "======================================"
echo "All benchmarks generated!"
echo "======================================"

