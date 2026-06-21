import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)
sns.set_style('whitegrid')

df = pd.read_csv('titanic.csv')

print(df.head())
print(df.info())
print(df.describe())
print(df.columns)

print(df['Survived'].value_counts())
print(df['Pclass'].value_counts())
print(df['Sex'].value_counts())

print(df.isnull().sum())

females = df[df['Sex'] == 'female']
print(females.head())

females_Survived = df[(df['Sex'] == 'female' ) & (df['Survived'] == 1)]
print(females_Survived.head())

print(df.groupby('Survived')['Age'].mean())

print(df.groupby(['Pclass', 'Survived'])['PassengerId'].count())

sns.countplot(x= 'Survived', data= df)
plt.show()

sns.boxplot(x= 'Survived', y= 'Age',data= df)
plt.show()

sns.histplot(df['Age'].dropna(), bins= 20, kde= True)
plt.show()

print(df['Survived'].value_counts(normalize= True) * 100)

df.groupby('Sex')['Survived'].value_counts(normalize= True).plot(kind= 'bar', title= 'Survival per Sex')
plt.show()

sns.barplot(x='Pclass', y='Survived', data=df, estimator=lambda x: 100*sum(x)/len(x))
plt.title("Survival Percentage by PClasses")
plt.ylabel("Percentage Survived")
plt.show()

df['AgeGroup'] = pd.cut(df['Age'], bins= [0, 12, 29, 55, 100], labels= ['Kid', 'Young', 'MidAge', 'Old'])

sns.barplot(x= 'AgeGroup', y= 'Survived', data= df)
plt.show()

pivot = pd.pivot_table(
    df,
    index=['Sex', 'Pclass'],
    values='Survived',
    aggfunc='mean'
)

sns.heatmap(pivot, annot=True, cmap='Blues')
plt.title("Survival Rate by Sex and Pclass")
plt.show()

df['FamilySize'] = df['SibSp'] + df['Parch'] + 1


df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.')

pivot2 = df.pivot_table(index= 'Sex', columns= 'Pclass', values= 'Survived', aggfunc= 'mean')
sns.heatmap(pivot2, annot=True, cmap="Blues")
plt.show()

sns.barplot(x='Title', y='Survived', data=df)
plt.title("Survival Percentage by Title")
plt.ylabel("Percentage Survived")
plt.show()