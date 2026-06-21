import numpy as np
import pandas as pd
import openpyxl
from bidi.algorithm import get_display
import arabic_reshaper

s = pd.Series([10, 20, 30], index= ['a', 'b', 'c'])

df = pd.DataFrame({
    'Name': ['Ali', 'Sara', 'Mina'],
    'Age': [25, 22, 24],
    'Score': [18, 15, 20]
})


df1 = pd.read_csv('melb_data.csv')
print(df1.head())
df2 = pd.read_excel('Scores.xlsx', dtype= {'شماره دانشجویی': str})
df2.columns = [get_display(arabic_reshaper.reshape(str(col))) for col in df2.columns]
for col in df2.columns:
    if df2[col].dtype == object:
        df2[col] = df2[col].apply(lambda x: get_display(arabic_reshaper.reshape(str(x))) if pd.notnull(x) else x)
print(df2.head(), df2.tail())