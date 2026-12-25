import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_energy_data.csv")

# Convert Datetime column
df["Datetime"] = pd.to_datetime(df["Datetime"])

# Daily energy consumption
df["Date"] = df["Datetime"].dt.date

daily_usage = df.groupby("Date")["Global_active_power"].mean()

print("Daily Energy Consumption:")
print(daily_usage.head())

# Plot daily consumption
plt.figure(figsize=(12, 5))
daily_usage.plot()

plt.title("Daily Average Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Global Active Power (kilowatts)")
plt.grid(True)

plt.tight_layout()
plt.show()