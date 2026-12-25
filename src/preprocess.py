import pandas as pd

# Load dataset
file_path = "dataset/household_power_consumption.txt"

df = pd.read_csv(
    file_path,
    sep=";",
    na_values=["?"],
    low_memory=False
)

# Check missing values before cleaning
print("Before Cleaning:")
print(df.isnull().sum())

# Sort data by date and time
df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    dayfirst=True
)

df = df.sort_values("Datetime")

# Fill missing numerical values
numeric_columns = df.select_dtypes(
    include="number"
).columns

df[numeric_columns] = df[numeric_columns].ffill()

# Check missing values after cleaning
print("\nAfter Cleaning:")
print(df.isnull().sum())

print("\nTotal Missing Values After Cleaning:")
print(df.isnull().sum().sum())

# Save cleaned dataset
output_path = "dataset/cleaned_energy_data.csv"

df.to_csv(output_path, index=False)

print("\nCleaned Dataset Saved Successfully!")
print("File Location:", output_path)