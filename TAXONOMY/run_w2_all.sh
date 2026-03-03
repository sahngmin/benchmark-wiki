#!/usr/bin/env bash
set -e

# 순서대로 실행할 root_node 값들
roots=(
  "Data Structures"
  "Operating Systems"
  "Computer Networking"
  "Database Systems"
  "Cryptography"
  "Computer Vision"
  "Natural Language Processing"
  "Thermodynamics"
  "Quantum Mechanics"
  "Electromagnetism"
  "Robotics"
  "Signal Processing"
  "Linear Algebra"
  "Calculus"
  "Graph Theory"
  "Game Theory"
  "Neuroscience"
  "Genetics"
  "Macroeconomics"
  "Cognitive Psychology"
)

# 파일 시스템 호환성을 위한 디렉토리 접미사 (소문자, 공백 제거)
dirs=(
  "datastructures"
  "operatingsystems"
  "computernetworking"
  "databasesystems"
  "cryptography"
  "computervision"
  "nlp"
  "thermodynamics"
  "quantummechanics"
  "electromagnetism"
  "robotics"
  "signalprocessing"
  "linearalgebra"
  "calculus"
  "graphtheory"
  "gametheory"
  "neuroscience"
  "genetics"
  "macroeconomics"
  "cognitivepsychology"
)

# 배열 길이 확인 (안전 장치)
if [ "${#roots[@]}" -ne "${#dirs[@]}" ]; then
  echo "Error: The lengths of roots and dirs arrays do not match."
  exit 1
fi

for i in "${!roots[@]}"; do
  root="${roots[$i]}"
  dir_suffix="${dirs[$i]}"
  output_dir="./w2exp6_4b_${dir_suffix}_d4b3"

  echo "Running for root_node='${root}', output_dir='${output_dir}'"
  python generate_doc_w2exp6.py \
    --root_node "${root}" \
    --output_dir "${output_dir}" \
    --max_depth 4 \
    --branch 3

  python w2_query_combination_plot.py --input_path ${output_dir}/docs.json
  
done