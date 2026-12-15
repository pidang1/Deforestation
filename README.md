# Detecting and Forecasting Amazon Deforestation

**Pierre Dang, Shanie Hurvitz** · DS 4420 · Northeastern University

- **CNN (PyTorch):** classifies satellite images into 10 land-cover types, including forest vs. the land that replaces it.
- **AR(12) model (coded by hand in NumPy):** forecasts monthly deforestation from Brazil's DETER alerts.

## Results

| Model | Result |
|---|---|
| CNN, 40 epochs | 95.7% test accuracy |
| MLP baseline | 63.2% test accuracy |
| AR(12) vs. seasonal naive | RMSE 241 vs. 183 km² (one month ahead) |

## Structure

```
cnn/            CNN and MLP notebook, saved training histories
time_series/    AR model notebook and the monthly DETER series (deter_monthly.csv)
figures/        Report and poster plots
data/           Raw datasets (not tracked, see below)
```

## Data

- **EuroSAT RGB** (needed for the CNN, about 90 MB): download `EuroSAT_RGB.zip` from https://github.com/phelber/eurosat and unzip it into `data/EuroSAT_RGB/`, so the class folders are in `data/EuroSAT_RGB/EuroSAT_RGB/AnnualCrop/`, and so on.
- **DETER** (time series): the cleaned monthly series is already in `time_series/deter_monthly.csv`, so no download is needed. To rebuild it from scratch, download the DETER Amazon alerts shapefile from http://terrabrasilis.dpi.inpe.br (Downloads → DETER Amazônia), unzip it into `data/deter_amz/`, install `geopandas`, and set `REBUILD_FROM_RAW = True` in the notebook.

## How to run

```
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
.venv\Scripts\activate           # Windows
pip install -r requirements.txt  # for GPU support, install torch with the CUDA command from pytorch.org first
```

- **Time series:** open `time_series/deter_ar_timeseries.ipynb` and click **Run All**. It takes a few seconds and writes its figures to `figures/`.
- **CNN:** open `cnn/cnn_model.ipynb` and click **Run All**. If the saved weights (`cnn/best_cnn_40ep.pt`, `cnn/best_mlp_40ep.pt`) are present, the notebook loads them and skips training. Otherwise it trains both models from scratch (40 epochs each). Set `RETRAIN = True` to force retraining.
