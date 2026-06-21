import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor


df = pd.read_csv("melb_data.csv", encoding= 'utf-8')


df0 = df.copy()


df0['Price'] = pd.to_numeric(df0['Price'], errors='coerce')
df0['BuildingArea'] = pd.to_numeric(df0['BuildingArea'], errors='coerce')
df0['Rooms'] = pd.to_numeric(df0['Rooms'], errors='coerce')


df_base = df0.copy()
df_base['BuildingArea'] = df_base.groupby('Rooms')['BuildingArea'].transform(
    lambda x: x.fillna(x.median())
)


df_base['YearBuilt'] = df_base.get('YearBuilt').fillna(df_base.get('YearBuilt').median()) if 'YearBuilt' in df_base.columns else None
if 'Car' in df_base.columns:
    df_base['Car'] = df_base['Car'].fillna(0)


cat_cols = [c for c in df_base.columns if df_base[c].dtype == 'object']
for c in cat_cols:
    df_base[c] = df_base[c].fillna('Unknown')

print("Baseline — NaN counts:")
print(df_base.isnull().sum().sort_values(ascending=False).head(20))


df_knn = df0.copy()

num_cols = ['Price', 'BuildingArea', 'Rooms']
num_cols = [c for c in num_cols if c in df_knn.columns]


def cap_iqr(s):
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5*iqr
    upper = q3 + 1.5*iqr
    return s.clip(lower, upper)

for c in num_cols:
    df_knn[c + '_capped'] = cap_iqr(df_knn[c])


impute_cols = [c + '_capped' for c in num_cols]

if 'YearBuilt' in df_knn.columns:
    df_knn['YearBuilt_num'] = pd.to_numeric(df_knn['YearBuilt'], errors='coerce')
    impute_cols.append('YearBuilt_num')


scaler = StandardScaler()
scaled = scaler.fit_transform(df_knn[impute_cols])


weights = np.ones(len(impute_cols))
for i, col in enumerate(impute_cols):
    if 'BuildingArea' in col:
        weights[i] = 2.0



scaled_weighted = scaled * weights


imputer = KNNImputer(n_neighbors=5, weights="distance")
imputed_scaled = imputer.fit_transform(scaled_weighted)


imputed_scaled_unweighted = imputed_scaled / weights

imputed_original = scaler.inverse_transform(imputed_scaled_unweighted)


for i, col in enumerate(impute_cols):
    orig_col = col.replace('_capped','').replace('YearBuilt_num','YearBuilt')
    df_knn[orig_col + '_imputed'] = imputed_original[:, i]


if 'BuildingArea' in df_knn.columns:
    df_knn['BuildingArea_filled'] = df_knn['BuildingArea']
    mask = df_knn['BuildingArea_filled'].isnull()
    df_knn.loc[mask, 'BuildingArea_filled'] = df_knn.loc[mask, 'BuildingArea_imputed']

print("KNN approach — NaN counts after imputation (check key cols):")
print(df_knn[['BuildingArea','BuildingArea_filled','Price','Rooms']].isnull().sum())


print("Baseline BuildingArea NaN:", df_base['BuildingArea'].isnull().sum())
print("KNN BuildingArea_filled NaN:", df_knn['BuildingArea_filled'].isnull().sum())


print("Baseline mean/median BuildingArea:", df_base['BuildingArea'].mean(), df_base['BuildingArea'].median())
print("KNN mean/median BuildingArea:", df_knn['BuildingArea_filled'].mean(), df_knn['BuildingArea_filled'].median())


plt.figure(figsize=(10,5))
sns.kdeplot(df_base['BuildingArea'].dropna(), label='Baseline (Rooms median)')
sns.kdeplot(df_knn['BuildingArea_filled'].dropna(), label='KNN weighted', linestyle='--')
plt.legend()
plt.title('BuildingArea distribution: Baseline vs KNN-weighted')
plt.show()


def evaluate_model(df_input, building_area_col):
    dfm = df_input.copy()
    dfm = dfm[dfm['Price'].notnull()].copy()
    features = []
    if 'Rooms' in dfm.columns:
        features.append('Rooms')
    if building_area_col in dfm.columns:
        features.append(building_area_col)
    cat = []
    if 'Type' in dfm.columns:
        cat.append('Type')
    if 'Regionname' in dfm.columns:
        cat.append('Regionname')
    dfm = dfm.dropna(subset=features)
    X_num = dfm[features]
    X_cat = dfm[cat] if cat else None
    y = dfm['Price']

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat),
        ], remainder='passthrough'
    )

    model = Pipeline([
        ('pre', preprocessor),
        ('rf', RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    X = dfm[cat + features] if cat else dfm[features]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return {'rmse': rmse, 'mae': mae, 'r2': r2}

res_base = evaluate_model(df_base, 'BuildingArea')
res_knn = evaluate_model(df_knn, 'BuildingArea_filled')

print("Baseline model metrics:", res_base)
print("KNN-weighted model metrics:", res_knn)