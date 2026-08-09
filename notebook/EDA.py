import pandas as pd

# Load dataset
df = pd.read_csv("data/salary.csv")

# First 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset shape
print("\nShape:")
print(df.shape)

# Column names
print("\nColumns:")
print(df.columns.tolist())

# Dataset information
print("\nInfo:")
print(df.info())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical summary
print("\nSummary:")
print(df.describe(include="all"))