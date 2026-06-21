# ============================
# Imputation comparison pipeline
# ============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from time import time

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import KNNImputer, IterativeImputer
from sklearn.linear_model import BayesianRidge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------- assume df0 is your cleaned base DataFrame from before ----------
# If you don't have df0, load your csv:
df = pd.read_csv('melb_data.csv')

# df0 = pd.read_csv("melb_data.csv")
df0 = df.copy()   # or df0 if you kept the original copy

# ensure numeric types for key cols
for c in ['Price','BuildingArea','Rooms','Landsize','Bathroom','Bedroom2']:
    if c in df0.columns:
        df0[c] = pd.to_numeric(df0[c], errors='coerce')

# select numeric columns we will impute (choose the ones important to modeling)
num_cols = [c for c in ['Price','BuildingArea','Rooms','Landsize','Bathroom','Bedroom2'] if c in df0.columns]
print("Numeric columns considered for imputation:", num_cols)

# Helper: cap outliers by IQR (optional, used before imputation)
def cap_iqr(series):
    if series.dropna().empty:
        return series
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return series.clip(lower, upper)

# Make baseline copy
df_base = df0.copy()
# Baseline simple imputation: median for numeric
df_base_simple = df_base.copy()
for c in num_cols:
    med = df_base_simple[c].median()
    df_base_simple[c] = df_base_simple[c].fillna(med)

# ========== KNN approach (like before, with weighting via scaling*weights) ==========
df_knn = df0.copy()

# 1) cap outliers on the chosen numeric cols (we'll work on capped copies)
for c in num_cols:
    df_knn[c + '_capped'] = cap_iqr(df_knn[c])

impute_cols = [c + '_capped' for c in num_cols]

# 2) scaling
scaler_knn = StandardScaler()
scaled_knn = scaler_knn.fit_transform(df_knn[impute_cols])

# 3) weights array (example: emphasize BuildingArea by factor 2)
weights = np.ones(len(impute_cols))
for i, col in enumerate(impute_cols):
    if 'BuildingArea' in col:
        weights[i] = 2.0
    # you can tweak other weights here

scaled_weighted = scaled_knn * weights

# 4) KNN impute on weighted scaled matrix
imputer_knn = KNNImputer(n_neighbors=5, weights='distance')
start = time()
imputed_scaled = imputer_knn.fit_transform(scaled_weighted)
end = time()
print(f"KNN imputer done in {end-start:.2f}s")

# invert weighting & scaling
imputed_scaled_unweighted = imputed_scaled / weights
imputed_original_knn = scaler_knn.inverse_transform(imputed_scaled_unweighted)

# place back into df_knn
for i, col in enumerate(impute_cols):
    orig = col.replace('_capped','')
    df_knn[orig + '_knn'] = imputed_original_knn[:, i]

# create final filled column (use original if exists else knn)
for orig in num_cols:
    filled_col = orig + '_knn_filled'
    df_knn[filled_col] = df_knn[orig].copy()
    mask = df_knn[filled_col].isnull()
    df_knn.loc[mask, filled_col] = df_knn.loc[mask, orig + '_knn']

# ========== Iterative Imputer (BayesianRidge / linear) ==========
df_it_lin = df0.copy()
# we will scale numeric features before iterative imputer (helps some estimators)
scaler_it = StandardScaler()
it_cols = num_cols.copy()

# prepare numeric matrix (keep NaNs)
X_it = df_it_lin[it_cols].values  # may contain NaN

# scale (fit on non-nulls safely using sklearn scaler which ignores NaN in fit_transform? it doesn't;
#  so we will fit on rows without NaN for simplicity where possible)
# A safer approach: fit scaler on columns' non-null values individually
X_scaled = X_it.copy().astype(float)
for j, col in enumerate(it_cols):
    col_vals = df_it_lin[col].values
    # compute mean/std on non-null
    nonnull = ~np.isnan(col_vals)
    if nonnull.sum() > 0:
        mu = np.nanmean(col_vals)
        sigma = np.nanstd(col_vals)
        if sigma == 0 or np.isnan(sigma):
            sigma = 1.0
        # scale column
        X_scaled[nonnull, j] = (col_vals[nonnull] - mu) / sigma
        # keep NaNs as NaN
    else:
        # if all null, leave as is
        pass

# iterative imputer with BayesianRidge (default-like)
imp_lin = IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=42, sample_posterior=False)
start = time()
X_it_imputed = imp_lin.fit_transform(X_scaled)
end = time()
print(f"Iterative (BayesianRidge) done in {end-start:.2f}s")

# inverse scale the columns back to original scale using same mu/sigma used above
X_inv = X_it_imputed.copy()
for j, col in enumerate(it_cols):
    col_vals = df_it_lin[col].values
    nonnull = ~np.isnan(col_vals)
    if nonnull.sum() > 0:
        mu = np.nanmean(col_vals)
        sigma = np.nanstd(col_vals)
        if sigma == 0 or np.isnan(sigma):
            sigma = 1.0
        X_inv[:, j] = X_it_imputed[:, j] * sigma + mu

# place into dataframe
for j, col in enumerate(it_cols):
    df_it_lin[col + '_iter_lin'] = X_inv[:, j]

# ========== Iterative Imputer with non-linear estimator (RandomForest) ==========
df_it_rf = df0.copy()
# create scaled matrix similarly
X_it2 = df_it_rf[it_cols].values.astype(float)
X_scaled2 = X_it2.copy()
for j, col in enumerate(it_cols):
    col_vals = df_it_rf[col].values
    nonnull = ~np.isnan(col_vals)
    if nonnull.sum() > 0:
        mu = np.nanmean(col_vals)
        sigma = np.nanstd(col_vals)
        if sigma == 0 or np.isnan(sigma):
            sigma = 1.0
        X_scaled2[nonnull, j] = (col_vals[nonnull] - mu) / sigma

imp_rf = IterativeImputer(estimator=RandomForestRegressor(n_estimators=50, random_state=42),
                          max_iter=10, random_state=42, sample_posterior=False)
start = time()
X_it_imputed_rf = imp_rf.fit_transform(X_scaled2)
end = time()
print(f"Iterative (RandomForest) done in {end-start:.2f}s")

# inverse scale back
X_inv2 = X_it_imputed_rf.copy()
for j, col in enumerate(it_cols):
    col_vals = df_it_rf[col].values
    nonnull = ~np.isnan(col_vals)
    if nonnull.sum() > 0:
        mu = np.nanmean(col_vals)
        sigma = np.nanstd(col_vals)
        if sigma == 0 or np.isnan(sigma):
            sigma = 1.0
        X_inv2[:, j] = X_it_imputed_rf[:, j] * sigma + mu

for j, col in enumerate(it_cols):
    df_it_rf[col + '_iter_rf'] = X_inv2[:, j]

# ========== Comparison summaries ==========
def col_stats(df_in, col):
    return {
        'nan': int(df_in[col].isnull().sum()),
        'mean': float(df_in[col].dropna().mean()) if df_in[col].dropna().size>0 else np.nan,
        'median': float(df_in[col].dropna().median()) if df_in[col].dropna().size>0 else np.nan
    }

summary = {}
for col in num_cols:
    summary[col] = {
        'baseline_nan': col_stats(df_base_simple, col),
        'knn_nan': col_stats(df_knn, col + '_knn_filled') if (col + '_knn_filled') in df_knn.columns else None,
        'iter_lin': col_stats(df_it_lin, col + '_iter_lin'),
        'iter_rf': col_stats(df_it_rf, col + '_iter_rf'),
    }

import pprint
pp = pprint.PrettyPrinter(indent=2)
print("\n=== Summary stats per column (nan / mean / median) ===")
pp.pprint(summary)

# ========== Visual comparison for one key column (e.g., BuildingArea) ==========
plot_col = 'BuildingArea'
plt.figure(figsize=(10,5))
# original (non-null)
sns.kdeplot(df0[plot_col].dropna(), label='original (non-null)', fill=False)
# baseline
sns.kdeplot(df_base_simple[plot_col].dropna(), label='baseline median', linestyle='--')
# knn
sns.kdeplot(df_knn[plot_col + '_knn_filled'].dropna(), label='knn-weighted', linestyle='-.')
# iterative linear
sns.kdeplot(df_it_lin[plot_col + '_iter_lin'].dropna(), label='iterative-linear', linestyle=':')
# iterative rf
sns.kdeplot(df_it_rf[plot_col + '_iter_rf'].dropna(), label='iterative-rf', linestyle='-')
plt.legend()
plt.title(f"Distribution comparison: {plot_col}")
plt.show()

# ========== Quick model evaluation (same evaluate_model helper as before) ==========
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

def evaluate_model_on(df_input, building_area_col):
    # simple features: Rooms + building area column; include Type and Regionname if available
    dfm = df_input.copy()
    dfm = dfm[dfm['Price'].notnull()].copy()
    features = []
    if 'Rooms' in dfm.columns:
        # try to prefer imputed versions if exist
        if 'Rooms_iter_rf' in dfm.columns:
            features.append('Rooms_iter_rf')
        elif 'Rooms_iter_lin' in dfm.columns:
            features.append('Rooms_iter_lin')
        elif 'Rooms_knn_filled' in dfm.columns:
            features.append('Rooms_knn_filled')
        else:
            features.append('Rooms')
    if building_area_col in dfm.columns:
        features.append(building_area_col)
    cat = [c for c in ['Type','Regionname'] if c in dfm.columns]
    # drop rows with NaN in chosen features
    dfm = dfm.dropna(subset=features)
    X = dfm[cat + features] if cat else dfm[features]
    y = dfm['Price']
    # pipeline
    preprocessor = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat),
    ], remainder='passthrough')
    model = Pipeline([
        ('pre', preprocessor),
        ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {
        'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred))),
        'mae': float(mean_absolute_error(y_test, y_pred)),
        'r2': float(r2_score(y_test, y_pred))
    }

# Evaluate using BuildingArea imputed columns
metrics = {}
# baseline
df_base_simple['BuildingArea_used'] = df_base_simple['BuildingArea']
metrics['baseline'] = evaluate_model_on(df_base_simple, 'BuildingArea_used')
# knn
metrics['knn'] = evaluate_model_on(df_knn, 'BuildingArea_knn_filled')
# iterative linear
metrics['iter_lin'] = evaluate_model_on(df_it_lin, 'BuildingArea_iter_lin')
# iterative rf
metrics['iter_rf'] = evaluate_model_on(df_it_rf, 'BuildingArea_iter_rf')

print("\n=== Model metrics comparison (using BuildingArea variants) ===")
pp.pprint(metrics)