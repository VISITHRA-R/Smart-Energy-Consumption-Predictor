import pandas as pd

file_path = "dataset/cleaned_energy_data.csv"

df = pd.read_csv(file_path)

print("Cleaned Dataset Loaded Successfully!")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nData Types:")
print(df.dtypes)