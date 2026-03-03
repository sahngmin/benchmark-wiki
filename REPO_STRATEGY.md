# Repository Strategy (Pipeline-First)

이 레포는 `WIKI/run_full_benchmark.py`를 중심으로 관리한다.
데이터 생성부터 실험, 플롯 생성까지의 기준 워크플로우는 이 파일이 단일 진입점(single entry point)이다.

## 1) Source of Truth
- 핵심 오케스트레이터: `WIKI/run_full_benchmark.py`
- 단계 스크립트(코드 자산):
  - `WIKI/1_install_topics.py`
  - `WIKI/2_encode_corpus.py`
  - `WIKI/3_run_cherry_pick_prompt.py`
  - `WIKI/4_run_query_experiment_3levels.py`
  - `WIKI/4_run_query_experiment_3levels_fixed.py`
  - `WIKI/plot_combined_results.py`
  - `WIKI/plot_combined_relatedness.py`
- 설정/스키마 자산: `WIKI/data/topic_config.py` 등 코드 기반 설정 파일

## 2) Git Tracking Rule
- Git에 포함(추적): 재현에 필요한 코드/설정/문서
- Git에서 제외(비추적): 실행으로 생성되는 대용량 산출물
  - 임베딩 캐시 (`WIKI/embeddings_cache_*`)
  - 실험 결과 디렉터리 (`WIKI/results_experiments_*`, `WIKI/RESULTS_with_HARDNEGATIVE*`)
  - 로컬 모델 가중치 (`models/`)
  - 생성 데이터셋 JSONL (`WIKI/data/dbpedia_style_400topics_*.jsonl`)

## 3) Commit Unit
- 커밋 단위는 `run_full_benchmark.py`의 단계 경계에 맞춘다.
  1. 데이터 준비 로직 변경
  2. 인코딩/체리픽 로직 변경
  3. 실험(3levels/fixed) 로직 변경
  4. 집계/플롯 로직 변경
- 한 커밋에 코드 변경 + 그 변경 근거(짧은 설명)를 함께 남긴다.

## 4) Branch Policy
- `main`: 재현 가능한 안정 버전
- `feature/<step-name>`: 단계별 기능 개발 (`feature/encode`, `feature/cherry-pick` 등)
- `exp/<topic>`: 실험용 임시 브랜치 (병합 전 코드 정리 필수)

## 5) Repro Checklist (Before Merge)
- `run_full_benchmark.py` 실행 경로/입출력 경로가 깨지지 않는지 확인
- 새로 추가한 파일이 생성 산출물인지(= `.gitignore` 대상인지) 점검
- 모델/데이터 버전 문자열(`BASE_DATA_VERSION`, `DATA_VERSION`) 변경 시 영향 범위 확인

## 6) Recommended Initialization
```bash
git init
git add .gitignore REPO_STRATEGY.md WIKI/*.py WIKI/data/topic_config.py
git commit -m "Initialize pipeline-first benchmark repository"
```
