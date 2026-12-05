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
cnn/       CNN and MLP notebook
[ts]/      AR model notebook   <- update folder name
figures/   Report and poster plots
data/      Datasets (not tracked)
```

## Data

- **EuroSAT RGB:** https://github.com/phelber/eurosat → extract to `data/EuroSAT_RGB/`
- **DETER:** http://terrabrasilis.dpi.inpe.br

## How to run

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install torch torchvision    # use the CUDA command from pytorch.org for GPU support
pip install numpy matplotlib scikit-learn statsmodels ipykernel
```

Open `cnn/cnn_model.ipynb` and click **Run All**. Saved training histories are loaded by default; set `RETRAIN = True` to train the models from scratch. Model weights (`.pt`) are not tracked by git, so a fresh clone retrains automatically.
