# Relief Demand Forecasting Under Uncertainty — Quantile LSTM for Nepal Floods

Forecasts next week's number of flood / heavy-rain incidents in Jhapa, Morang and Sunsari
(Koshi Province, Nepal) as P10 / P50 / P90 quantiles, using:

* BIPAD Portal incident export (Government of Nepal), May 2016 – Oct 2025
* NASA POWER daily rainfall, temperature and humidity, Jan 2016 – Oct 2025

## Web app

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Pick a district, a week and a rainfall scenario to get a live P10 / P50 / P90 forecast, and browse the test results,
the model comparison and the data. The app runs the trained networks with plain numpy, so it does not need PyTorch.

To deploy on Streamlit Community Cloud: New app -> this repository -> branch `main` -> main file `streamlit_app.py`.

## Folder layout

```
streamlit_app.py     the web app
models/              quantile_lstm.npz  (trained weights, 5 seeds x 2 settings)
data/raw/            original downloads (BIPAD CSV + 3 NASA POWER CSVs)
data/processed/      weekly_panel.csv  (1,485 district-weeks)
src/prepare_data.py  step 1: build the weekly panel
src/eda.py           step 2: data analysis tables + figures
src/train_evaluate.py step 3: Quantile LSTM + comparison models, test 2024-2025
src/compare_models.py step 4: head-to-head comparison (Q-LSTM vs Q-GBM vs LSTM-SVR), figures 07-09
src/verify_report.py step 5: recomputes every report number from the raw data and results
src/export_models.py step 6: saves the trained networks for the web app and checks them
src/numpy_lstm.py    the network's forward pass in numpy, used by the app
notebooks/           the same pipeline as one executed Jupyter notebook
outputs/results/     metrics.csv, test_predictions.csv, eda_*.csv, run_info.json, ...
outputs/figures/     PNG charts
```

## Reproduce the results (Windows / Linux / Mac)

```
pip install -r requirements-train.txt
python src/prepare_data.py
python src/eda.py
python src/train_evaluate.py      # about 1-2 minutes on a CPU
python src/compare_models.py
python src/verify_report.py       # prints PASS / FAIL for every number used in the report
python src/export_models.py       # only needed to rebuild models/quantile_lstm.npz
```

Or open `notebooks/relief_forecasting_quantile_lstm.ipynb` and run all cells.
Results are reproducible with the versions listed in `requirements-train.txt`: seeds are fixed, and repeated runs gave
identical predictions with torch 2.15.0. Another PyTorch version can give slightly different numbers.

## Key test results (2024-01 to 2025-10, setting B = with that week's rainfall)

| Model | Pinball loss | AUC of P90 | Flood weeks flagged (of 39) | Quiet weeks flagged (of 246) |
|---|---|---|---|---|
| Quantile LSTM | 0.0533 | 0.899 | 22 | 18 |
| Quantile gradient boosting | 0.0552 | 0.770 | 20 | 31 |
| Seasonal climatology | 0.0584 | 0.726 | 25 | 47 |
| LSTM-SVR hybrid | point only | 0.714 | 1 | 0 |
