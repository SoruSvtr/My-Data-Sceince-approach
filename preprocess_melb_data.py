import numpy as np
import pandas as pd
from  matplotlib import pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

pd.set_option('display.max_columns', None)
sns.set_style('whitegrid')

df = pd.read_csv('melb_data.csv', encoding="utf-8")

print(df.head(), end= '\n\n')
print(df.info(), end= '\n\n')
print(df.describe(), end= "\n\n")
print(df.shape)

null_percent = df.isnull().mean() * 100

print(null_percent.sort_values(ascending= False))

df['Price'] = df['Price'].fillna(df['Price'].median())

# df = df.dropna(thresh= len(df) * 0.5, axis= 1)

df['YearBuilt'] = df['YearBuilt'].fillna(df['YearBuilt'].median())

df['Car'] = df['Car'].fillna(0)

df = df.drop(columns= ['CouncilArea'])

print(df.isnull().sum().sort_values(ascending= False))

sns.boxplot(x= df['Price'])
plt.show()

df_rooms = df.copy()
df_rooms['BuildingArea'] = df_rooms.groupby('Rooms')['BuildingArea'].transform(lambda x: x.fillna(x.median()))

df_rooms_type = df.copy()
df_rooms_type['BuildingArea'] = df_rooms_type.groupby(['Rooms', 'Regionname', 'Type'])['BuildingArea'].transform(lambda x: x.fillna(x.median()))


print(df_rooms['BuildingArea'].isnull().sum())
print(df_rooms_type['BuildingArea'].isnull().sum())


print(df_rooms['BuildingArea'].mean(), df_rooms['BuildingArea'].median())

print(df_rooms_type['BuildingArea'].mean(), df_rooms_type['BuildingArea'].median())

sns.kdeplot(df_rooms['BuildingArea'], label= 'Rooms Only', fill= True)
sns.kdeplot(df_rooms_type['BuildingArea'], label= 'Rooms + Regionname + Type', fill= True)

plt.title('Distribution of BuildingArea After Imputation')
plt.xlabel('BuildingArea')
plt.ylabel('Density')
plt.legend()
plt.show()


# df = pd.get_dummies(df, columns= ['Type', 'Regionname'])

# scaler = StandardScaler()

# df[['Rooms', 'Price']] = scaler.fit_transform(df[['Rooms', 'Price']])

print(df.info())