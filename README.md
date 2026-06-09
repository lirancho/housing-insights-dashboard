# 🏠 Housing Insights

An interactive **Streamlit** dashboard with a dark-glassmorphism design for exploring a housing dataset, paired with a **Linear Regression** model that predicts property prices in real time.

## Features

### 📊 Overview
- **Key Metrics** — 8 live KPI cards: median & average price, price range, property count, avg price/sqft, avg living area, avg rooms, avg year built and waterfront share. All respond to the active filters.
- **6 styled charts** — price distribution (with median/mean markers), living area vs price with trendline, average price by bedrooms, median price by build decade, warm/cold correlation heatmap, and a condition donut.

### 🔍 Explorer
- Sort the data by any column (controls or column headers).
- Price rendered as in-table progress bars.
- Download the filtered data as CSV.

### 🧪 Model Lab
- `StandardScaler + LinearRegression` pipeline trained on an **80/20 split** (`random_state=42`).
- Quality KPIs: **R², Adjusted R², RMSE, MAE, MAPE**, train-vs-test R² and 5-fold cross-validation.
- Diagnostics: actual-vs-predicted, residual plot, and standardized coefficient influence.
- Preprocessing report — numeric coercion, duplicate/invalid-row removal, and IQR outlier capping on `price` and `sqft_lot`.

### ✨ Predict
- Enter any property's details in a grouped form (size, rooms, quality & age).
- Get an instant valuation in an animated gradient card with a ± RMSE expected range, market percentile, and extrapolation warnings.

### 🎛️ Sidebar
- **Filters for all 12 features** — range sliders for continuous features, multiselects for discrete ones, and a waterfront toggle, with a live match counter and reset.
- **Upload an additional dataset (CSV)** — rows with the same columns are appended to the base data; charts, filters and the model retrain on the combined set.

## Dataset

`Project housing data .csv` — 2,999 properties with 12 numeric columns:

| Column | Description |
|--------|-------------|
| `price` | Sale price (prediction target) |
| `bedrooms`, `bathrooms`, `floors` | Room / floor counts |
| `sqft_living`, `sqft_lot`, `sqft_above`, `sqft_basement` | Areas in square feet |
| `waterfront` | 1 = waterfront property |
| `view` | View score 0–4 |
| `condition` | Condition grade 1–5 |
| `yr_built` | Year built |

## Run locally

```bash
pip install streamlit pandas numpy scikit-learn plotly
streamlit run app.py
```

Then open http://localhost:8501.

## Project structure

```
├── app.py                      # Streamlit app (UI + preprocessing + model)
├── style.css                   # Glassmorphism theme
├── .streamlit/config.toml      # Dark theme configuration
└── Project housing data .csv   # Dataset
```
