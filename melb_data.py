import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)
sns.set_style('whitegrid')

df = pd.read_csv('melb_data.csv')

print(df.head())

# sns.histplot(df['Price'], bins= 30, kde= True)
# plt.title('Distribution of Price')
# plt.xlabel("Price")
# plt.show()

# sns.boxplot(x= 'Regionname',y= 'Price', data= df)
# plt.title('Price Distribution by Region')
# plt.xticks(rotation= 45)
# plt.show()

df['Price_Per_Room'] = df['Price'] / df['Rooms']

# sns.scatterplot(x= 'Rooms', y= 'Price_Per_Room', data= df)
# plt.show()

pivot1 = pd.pivot_table(df, index= ['Regionname', 'Type'], columns= 'Rooms', values= 'Price_Per_Room', aggfunc= 'mean')

sns.clustermap(pivot1.fillna(0), standard_scale= 1, cmap= 'Blues')
plt.show()

# Unit_Style = df['Type'].value_counts()

# sns.boxplot(x= "Type", y= "Price", data= df)
# plt.show()

# pivot2 = pd.pivot_table(df, index= ['Type', 'Rooms'], values= 'Price', aggfunc= 'mean')
# sns.heatmap(pivot2, annot= True, cmap= "Blues")
# plt.show()