# README

## Files

| File | Purpose |
|---|---|
| `data_pipeline.py` | CSV loading, trip reconstruction, tensor/matrix builders |
| `rnn_model.py` | Two-layer 128-hidden LSTM + MAE trainer |
| `random_forest_model.py` | RF baseline + random-search tuning + feature importance |
| `train.py` | CLI entry point |
| `visualize.py` | Training curves and prediction plots |
| `run_slurm.sh` | SLURM job script |
| `requirements.txt` | Python dependencies |

## Quick Start

```bash
pip install -r requirements.txt

# Both models
python train.py --csv data1.csv data2.csv data3.csv data4.csv

# RNN only
python train.py --csv *.csv --model rnn

# Cache processed trips so re-runs skip the slow load
python train.py --csv *.csv --cache-dir trips_cache
python train.py --csv *.csv --cache-dir trips_cache --model rnn --epochs 100
```

### SLURM
```bash
sbatch run_slurm.sh
```

## Outputs

```
outputs/
  best_rnn.pt # best RNN checkpoint (lowest val MAE)
  rf_model.joblib # serialised Random Forest
  rnn_training_curves.png # train/val MAE and RMSE per epoch
  rnn_sample_prediction.png # predicted vs actual for one sample trip
  results.json # final test MAE/RMSE for both models
```
