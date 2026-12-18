# Process-Guided GraphSAGE for River Water Temperature Prediction

Author: Hajar Aderdour  
Master's in Big Data Analytics, Al Akhawayn University

## Project Overview

This project investigates river water temperature prediction
at spatially held-out reaches in the Delaware River Basin.

## Dataset

- 455 river reaches
- 730 daily time steps (2018–2019)
- 10 input features
- 50 training reaches
- 7 validation reaches
- 14 held-out test reaches

## Experiment Mapping

| Experiment | Data | Prompts | Notebook | Results |
|---|---|---|---|---|
| exp01 Baseline | data/processed/ | N/A | notebooks/exp01_baseline.ipynb | results/exp01_baseline/ |
| exp02 Optimization | data/processed/ | N/A | notebooks/exp02_optimization.ipynb | results/exp02_optimization/ |
| exp03 Process-guided | data/processed/ | N/A | notebooks/exp03_process_guided.ipynb | results/exp03_process_guided/ |
| exp04 Reproducibility | data/processed/ | N/A | notebooks/exp04_reproducibility.ipynb | results/exp04_reproducibility/ |
| exp05 Final evaluation | data/processed/ | N/A | notebooks/exp05_final_evaluation.ipynb | results/exp05_final_evaluation/ |

## Main Findings

- GraphSAGE A overall test RMSE: 1.9078°C.
- GraphSAGE B high-temperature test RMSE: 2.8999°C.
- Process guidance reduced hot-condition RMSE by 4.11%.
- High-temperature F1 increased from 0.5623 to 0.5864.
- Pretraining increased overall RMSE by 1.33%.

## Reproducibility

The executed notebooks, processed arrays, model checkpoints
and experimental results are preserved.

Original environment: Python 3.9, PyTorch 1.10.2,
NumPy 1.23.4 and Optuna 4.4.0.

Read notebooks in numerical order. For evaluation without
retraining, use exp05_final_evaluation.ipynb with the
provided processed data and saved checkpoints.

Raw-data preprocessing and hyperparameter optimization
require the additional original data described in
data/raw/README.md.

Repository paths were reorganized without rerunning training.

## Limitations

The study evaluates one river network, one spatial split
and three random seeds. Results do not establish
statistical significance or biological thermal refugia.

## Generative AI Acknowledgment

Generative AI assisted with coding, troubleshooting,
interpretation and scientific communication.

## Documentation

Final paper and presentation files belong in documentation/.
