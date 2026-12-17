# Soil Temperature Estimator

A Streamlit app that estimates **typical soil temperature at depth** from simple weather inputs, for **New York** and **Texas**.

Live app: https://soiltemperatureprediction.streamlit.app/

## How it works

1. Choose a region: New York, Texas, or compare both.
2. Enter the date, air temperature and rainfall (°C or °F, mm or inches).
3. Optionally add recent weather: the average air temperature and total rainfall of the **past 7 days** or **past 15 days**. The matching model is then used automatically.
4. Press **Estimate soil temperature** to get the temperature at each depth, a depth profile, the typical error of the model, and a CSV download.

The estimates are typical values for the given conditions, not forecasts. Each region always uses its own model. Inputs outside the range the model was trained on trigger a warning.

| Region   | Model               | Depths (m)         | Variants                 |
|----------|---------------------|--------------------|--------------------------|
| New York | Random Forest       | 0.3, 0.6, 0.9, 1.2 | baseline, 7-day, 15-day  |
| Texas    | Neural network (ANN)| 0.9, 1.8           | baseline, 7-day, 15-day  |

"Typical error" is the root-mean-square error of the model at that depth in time-blocked cross-validation.

## Repository layout

| Path | Content |
|------|---------|
| `app.py` | Streamlit interface |
| `core.py` | Prediction logic (unit conversion, features, models, range warnings) |
| `models/` | Final New York Random Forests (`.joblib`) and Texas ANN weights (`.npz`, NumPy only, no PyTorch needed) |
| `model_info.json` | Features, typical errors and training ranges per model |
| `.streamlit/config.toml` | App theme |
| `notebooks/` | Modelling notebooks (`Site2_to_Site1.ipynb`, `Texas_MultiOutput_Soil_Temperature_Modeling.ipynb`), `texas_masked_models.py` and the cleaned input data |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

`scikit-learn` is pinned to 1.7.0 because the Random Forests were saved with that version.

## Notebooks

The notebooks in `notebooks/` contain the full modelling work (New York site-to-site transfer and Texas multi-output models). Run them from inside the `notebooks/` folder; they need the three `.xlsx` files and `texas_masked_models.py` next to them (PyTorch is required for the Texas notebook).

## License

MIT, see [LICENSE](LICENSE).
