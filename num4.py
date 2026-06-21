import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns


df = pd.DataFrame({
    'Name': ['Ali', 'Sara', 'Mina'],
    'Weight': [80, 45, 60],
    'Height': [1.8, 1.65, 1.7]
})

print(df)

df['BMI'] = df['Weight'] / (df['Height'] ** 2)

df['Status'] = df['BMI'].apply(lambda x: 'UnderWeight' if x < 18.5 else ('Healthy' if x >= 18.5 and x < 25 else 'OverWeight'))
print(df)

df['Height'] *= 100
print(df)

df['OverWeight'] = df['BMI'].apply(lambda x: True if x > 25 else False)
print(df)

mask1 = df['BMI'] < 20
print(df[mask1])

mask2 = df['Name'].str.startswith('M')
print(df[mask2])

mean = np.mean(df['BMI'])
median = np.median(df['BMI'])
maximum = np.max(df['BMI'])

print('Average BMI: ', mean)
print('Median of BMIs: ', median)
print('Maximum of BMIs: ', maximum)

print('\n\n')

sorted_df1 = df.sort_values(by= 'BMI')
print(sorted_df1)

print('\n\n')

sorted_df2 = df.sort_values(by= 'Name')
print(sorted_df2)

percentages = df['Status'].value_counts(normalize= True) * 100
print(percentages)

# healthy_percent = (df['Status'] == 'Healthy').mean() * 100
# print('Healthy %: ', healthy_percent)

# sns.set_style('whitegrid')
# plt.rcParams['figure.dpi'] = 100

# sns.countplot(x= 'Status', data= df)
# plt.title('Count of Status Categories')
# plt.xlabel('Status')
# plt.ylabel('Count')
# plt.xticks(rotation= 0)
# plt.tight_layout()
# plt.show()

# sns.histplot(df['BMI'], bins= 5, kde= True)
# plt.title('Distribution of BMI')
# plt.xlabel('BMI')
# plt.ylabel('Count')
# plt.show()

# plt.figure(figsize= (6, 4))
# sns.scatterplot(x= 'Height', y= 'Weight', data= df)

# for i, row in df.iterrows():
#     plt.text(row['Height'] + 0.5, row['Weight'] + 0.5, row['Name'], fontsize= 9)
# plt.title('Weight vs Height')
# plt.xlabel('Height (cm)')
# plt.ylabel('Weight (kg)')
# plt.show()

# plt.figure(figsize= (6, 4))
# sns.boxplot(x= 'Status', y= 'BMI', data= df)
# plt.title('BMI Distribution by Status')
# plt.show()

# plt.figure(figsize= (6, 4))
# df.groupby('Status')['BMI'].mean().sort_values().plot(kind= 'bar')
# plt.ylabel('Mean BMI')
# plt.title('Mean BMI per Status')
# plt.tight_layout()
# plt.show()

ages = [25, 22, 30]

df['Ages'] = ages

df['AgeGroup'] = pd.cut(df['Ages'], bins= [0, 24, 29, 100], labels= ['Young', 'MidAge', 'Senior'])

print(df)

print(df.groupby('AgeGroup', observed= False)['BMI'].mean())
print(df.groupby('AgeGroup', observed= False)['Weight'].max())

print(df.groupby('Status', observed= False)[['Height', 'Weight']].mean())

df.groupby('AgeGroup')['BMI'].mean().plot(kind= 'bar', title= 'Mean BMI per AgeGroup')
plt.show()

df.groupby('Status')['Weight'].mean().plot(kind= 'bar', title= 'Mean Weight per Status')
plt.show()

print(df.groupby('Status')['BMI'].agg(['mean', 'max', 'min']))

print(pd.pivot_table(df, index= 'Status', values= 'BMI', aggfunc= 'mean'))

print(pd.pivot_table(df, index= 'Status', columns= 'AgeGroup',values= 'BMI', aggfunc= 'mean'))


pivot = pd.pivot_table(df, index= 'Status', columns= 'AgeGroup',values= 'BMI', aggfunc= 'mean')
sns.heatmap(pivot, annot= True, cmap= 'Blues')
plt.show()