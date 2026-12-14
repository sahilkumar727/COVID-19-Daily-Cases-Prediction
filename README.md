# COVID-19 Daily Cases Prediction

An educational time-series regression project that estimates daily new COVID-19 cases from historical lag features for a selected country.

## Features
- Reads a local Our World in Data CSV or downloads it when absent
- Supports both `country` and `location` column naming
- Builds lag features from prior days
- Chronological 80/20 train/test split to reduce time leakage
- Decision Tree regression baseline
- MAE/RMSE metrics and actual-vs-predicted chart

## Dataset
Source: [Our World in Data COVID-19 dataset](https://github.com/owid/covid-19-data). The large raw CSV is intentionally not committed. Download the CSV and save it as `owid-covid-data.csv`, or let the script download it.

## Setup and run
```bash
pip install -r requirements.txt
python covid19_prediction.py --country India --data owid-covid-data.csv
```

## Project structure
- `covid19_prediction.py` — data loading, lag features, training and evaluation
- `requirements.txt` — dependencies
- `DATASET_SOURCE.txt` — source and download note
- `ARCHITECTURE.md` — workflow diagram

## Important limitation
This is an educational baseline, not a public-health forecasting system. Reporting changes, testing rates, variants, interventions and policy changes are not modelled. Do not use its estimates for medical or policy decisions.
