import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
import math


df = pd.read_csv("melb_data.csv")

df['Rooms'] = df['Rooms'].replace(0, np.nan)
df['Price_per_Room'] = df['Price'] / df['Rooms']

df['Building_Density'] = df['BuildingArea'] / df['Landsize']

df['Age_of_House'] = 2025 - df['YearBuilt']

features = ['Price_per_Room', 'Building_Density', 'Age_of_House']

# for f in features:
#     plt.figure()
#     sns.scatterplot(x= df[f], y= df['Price'])
#     plt.title(f'{f} vs Price')
#     plt.xlabel(f'{f}')
#     plt.ylabel('Price')
#     plt.show()

cols = ['Price','Building_Density','BuildingArea','Landsize']
corr = df[cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation matrix')
plt.show()

sns.pairplot(df[['Price','Building_Density','BuildingArea','Landsize']].dropna(), 
             vars=['Building_Density','BuildingArea','Landsize','Price'],
             kind='scatter', diag_kind='kde', plot_kws={'alpha':0.5})
plt.show()

print(df.info())
print(df.shape)

print(type(math.pi))