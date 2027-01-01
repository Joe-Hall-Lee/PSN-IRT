# Lost in Benchmarks? Rethinking Large Language Model Benchmarking with Item Response Theory

Official implementation of the AAAI 2026 paper *[Lost in Benchmarks? Rethinking Large Language Model Benchmarking with Item Response Theory](https://arxiv.org/abs/2505.15055)*.

![PSN-IRT](https://github.com/Joe-Hall-Lee/PSN-IRT/blob/main/assets/main-fig.png)

## Overview

This repository provides **PSN-IRT**, short for Pseudo-Siamese Network for Item Response Theory, a deep learning framework grounded in Item Response Theory for estimating model abilities and item parameters from binary response data. PSN-IRT supports `1PL` through `4PL` parameterizations and estimates item difficulty, discrimination, guessing, and feasibility.

The repository includes:
- Neural IRT models: PSN-IRT, Deep-IRT, Semantic-IRT, and GNN-IRT.
- Training, checkpoint evaluation, and prediction-based evaluation pipelines.
- Tools for benchmark-level item parameter statistics, aggregate ranking, and item subset selection.
- Statistical significance tests and visualization utilities.

## Environment

Python 3.10+ with the following packages:

```bash
pip install numpy pandas scipy scikit-learn torch tqdm matplotlib seaborn
```

Run all commands from the repository root directory.

## Repository Structure

```
├── models/                     # Model implementations
│   ├── PSN_IRT.py              # PSN-IRT, 1PL-4PL
│   ├── Deep_IRT.py             # Deep-IRT baseline
│   ├── Semantic_IRT.py         # Embedding-based variant
│   └── GNN_IRT.py              # Graph-based variant
├── scripts/                    # Training and analysis scripts
│   ├── train.py                # Fit PSN-IRT on a response matrix
│   ├── evaluate_table2.py      # Prediction metrics and rank correlation
│   ├── irt_statistics.py       # Benchmark statistics and aggregate ranks
│   ├── benchmark_selection.py  # Item subset selection strategies
│   ├── run_bootstrap_test.py   # Significance tests
│   ├── plot_diff_disc.py       # Difficulty vs. discrimination plot
│   └── plot_icc.py             # Item characteristic curve plot
├── data/                       # Response matrices
├── results/                    # Estimated parameters, abilities, and predictions
└── assets/                     # Figures
```

## Data Format

- `data/combine.csv`: Binary response matrix with 12 models as rows and 41,871 items as columns. Entries are `1` for correct, `0` for incorrect, or blank when unobserved.
- `data/train.csv`, `data/test.csv`: Training and test splits over observed responses.
- `data/part1.csv`, `data/part2.csv`: Two disjoint halves of the response data for split-half consistency analysis.

Files in `results/`:
- `item_parameters.csv`: Columns `difficulty`, `discrimination`, `guessing`, `feasibility`.
- `student_abilities.csv`: Estimated latent abilities $\theta$.
- `test_predictions_psn_irt.csv`, `test_predictions_deep_irt.csv`: Columns `ground_truth`, `prediction`, `probability`.

Rows of `combine.csv` and ability files follow this model order:

`360GPT2-Pro`, `DeepSeek-V3`, `Doubao-Pro`, `Gemini-1.5`, `Gemma-2B`, `Hunyuan-Turbo`, `Mistral-7B`, `Moonshot-v1`, `Qwen-Plus`, `Qwen2.5-3B`, `Vicuna-7B`, `Yi-Lightning`.

Columns of `combine.csv` and `item_parameters.csv` map to benchmarks in this order, with 0-indexed inclusive ranges:

| Dataset | Column range |
|---|---|
| ARC-C | 0 – 294 |
| BBH | 295 – 6805 |
| Chinese SimpleQA | 6806 – 9805 |
| GPQA Diamond | 9806 – 10003 |
| GSM8K | 10004 – 11322 |
| HellaSwag | 11323 – 21364 |
| HumanEval | 21365 – 21528 |
| MATH | 21529 – 26528 |
| MBPP | 26529 – 27028 |
| MMLU | 27029 – 41070 |
| TheoremQA | 41071 – 41870 |

## Usage

### Parameter estimation on a response matrix

`scripts/train.py` fits PSN-IRT on a full response matrix and writes model abilities and item parameters:

```bash
python scripts/train.py \
    --data_path data/combine.csv \
    --max_epochs 30 \
    --batch_size 512 \
    --learning_rate 0.003 \
    --student_output results/student_abilities.csv \
    --item_param_output results/item_parameters.csv
```

### Predictive model training and evaluation

Train PSN-IRT or Deep-IRT on `data/train.csv` and evaluate on `data/test.csv`. PSN-IRT accepts `--model_type` as `1PL`, `2PL`, `3PL`, or `4PL`:

```bash
python models/PSN_IRT.py --model_type 4PL
python models/Deep_IRT.py
```

Evaluate a saved checkpoint or compute metrics from an existing prediction CSV:

```bash
python models/PSN_IRT.py --eval_only --checkpoint_path models/best_model_psn_irt.pth
python models/Deep_IRT.py --eval_only --checkpoint_path models/best_model_deep_irt.pth
python models/PSN_IRT.py --from_predictions --prediction_output results/test_predictions_psn_irt.csv
```

Output paths can be customized with `--prediction_output`, `--ability_output`, and `--item_param_output`. To compute ACC, F1, and AUC from prediction files, or Kendall's $\tau$ between two ability files:

```bash
python scripts/evaluate_table2.py
python scripts/evaluate_table2.py --ability_part1 path/to/abilities_part1.csv --ability_part2 path/to/abilities_part2.csv
```

### Benchmark statistics and item subset selection

Compute benchmark-level mean item parameters, rank benchmarks by `Total_Rank`, and generate a boxplot:

```bash
python scripts/irt_statistics.py
```

Results are saved to `results/dataset_analysis.csv` and `results/dataset_analysis_rankings.csv`, and the plot is saved to `images/benchmark_analysis.pdf`. Pass `--no_plot` to skip the plot.

Compare `All`, `Random`, K-Means medoid `Clustering`, `Discrim.`, and `Fisher` item selection strategies by variance and Kendall's $\tau$ with a reference ranking, with and without weak models:

```bash
python scripts/benchmark_selection.py
```

Use `--sizes` to set subset budgets, `--responses` and `--item_params` to set inputs, and `--output` to save a CSV summary.

### Variant models, significance tests, and plots

- Semantic-IRT uses per-item embeddings from `--item_emb`, a PyTorch tensor file:
  ```bash
  python models/Semantic_IRT.py --model_type 4pl
  ```
- GNN-IRT trains on `data/train.csv` and `data/test.csv`:
  ```bash
  python models/GNN_IRT.py --model_type 4pl
  ```
- Paired bootstrap and Wilcoxon tests on the prediction CSVs in `results/`:
  ```bash
  python scripts/run_bootstrap_test.py
  ```
- Scatter plot and item characteristic curve plots, saved to `images/` by default:
  ```bash
  python scripts/plot_diff_disc.py
  python scripts/plot_icc.py
  ```

## Citation

```bibtex
@article{zhou2026lost,
  title={Lost in Benchmarks? Rethinking Large Language Model Benchmarking with Item Response Theory},
  author={Zhou, Hongli and Huang, Hui and Zhao, Ziqing and Han, Lvyuan and Wang, Huicheng and Chen, Kehai and Yang, Muyun and Bao, Wei and Dong, Jian and Xu, Bing and Zhu, Conghui and Cao, Hailong and Zhao, Tiejun},
  journal={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={41},
  pages={35085--35093},
  year={2026},
  month=mar,
  publisher={Association for the Advancement of Artificial Intelligence (AAAI)},
  issn={2159-5399},
  doi={10.1609/aaai.v40i41.40814},
  url={https://doi.org/10.1609/aaai.v40i41.40814}
}
```
