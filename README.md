# benchmark_icml

Pipeline-first benchmark repository.

The canonical workflow is orchestrated by `WIKI/run_full_benchmark.py`.
This file is the source of truth for the end-to-end process from data generation to final plots.

## Project Layout
- `WIKI/`: end-to-end benchmark pipeline and analysis/plot scripts
- `TAXONOMY/`: taxonomy benchmark generation and analysis scripts
- `models/`: local model cache (ignored by Git)
- `REPO_STRATEGY.md`: Git/branch/commit strategy centered on `run_full_benchmark.py`

## Quick Start (Local or Server)
1. Create environment
```bash
bash scripts/setup_env.sh
```

2. Activate environment
```bash
source .venv/bin/activate
```

3. Run full WIKI pipeline
```bash
bash scripts/run_wiki_full.sh
```

## Reproducible Git Policy
- Track: code, configs, docs
- Ignore: generated embeddings/results, local model checkpoints, large runtime artifacts
- Details: see `REPO_STRATEGY.md`

## Git Initialization (already prepared)
If this directory is not initialized yet:
```bash
git init -b main
git add .
git commit -m "Initialize pipeline-first benchmark repository"
```

## Notes
- `run_full_benchmark.py` currently has Step 0/1 sections commented out. Adjust those blocks when you need fresh data/cherry generation.
- For remote server workflows, keep model downloads outside Git and sync only code branches.
