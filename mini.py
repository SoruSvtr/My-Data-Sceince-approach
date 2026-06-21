import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

data = {
    'Rooms': [2, 3, np.nan, 4, 3],
    'BuildingArea': [120, np.nan, 150 , 200, np.nan],
    'Price': [300000, 400000, 500000, np.nan, 450000]
}

df = pd.DataFrame(data)

print('Original Data:\n', df)

df_baseline = df.copy()

df_baseline['Rooms'] = df_baseline['Rooms'].fillna(df_baseline['Rooms'].mean())
df_baseline['BuildingArea'] = df_baseline['BuildingArea'].fillna(df_baseline['BuildingArea'].mean())
df_baseline['Price'] = df_baseline['Price'].fillna(df_baseline['Price'].mean())

print('\nAfter Baseline Imputation:\n', df_baseline)

df_knn = df.copy()

imputer = KNNImputer(n_neighbors= 2, weights= 'uniform')
df_knn_filled = pd.DataFrame(imputer.fit_transform(df_knn), columns= df_knn.columns)

print('\nAfter KNN Imputer Imputation:\n', df_knn_filled)