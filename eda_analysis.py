# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("Titanic.csv")

# Display First 5 Rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset Information
print("\nDataset Info:")
print(df.info())

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Fill Missing Values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin Column
df.drop('Cabin', axis=1, inplace=True)

# Check Duplicates
print("\nDuplicate Rows:", df.duplicated().sum())

# -----------------------------
# Visualization 1 - Survival Count
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.savefig("survival_count.png")
plt.show()

# -----------------------------
# Visualization 2 - Gender Distribution
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Sex', data=df)
plt.title("Gender Distribution")
plt.savefig("gender_distribution.png")
plt.show()

# -----------------------------
# Visualization 3 - Age Distribution
# -----------------------------
plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.show()

# -----------------------------
# Visualization 4 - Passenger Class
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', data=df)
plt.title("Passenger Class Distribution")
plt.savefig("pclass_distribution.png")
plt.show()

# -----------------------------
# Visualization 5 - Correlation Heatmap
# -----------------------------
plt.figure(figsize=(8,6))

numeric_df = df.select_dtypes(include=np.number)

sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()

# -----------------------------
# Visualization 6 - Survival by Gender
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.savefig("survival_by_gender.png")
plt.show()

# -----------------------------
# Insights
# -----------------------------
print("\nKey Insights:")
print("1. Females survived more than males.")
print("2. First-class passengers had higher survival rates.")
print("3. Age has some influence on survival.")
print("4. Fare and passenger class are correlated.")