import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_energy_data.csv")

# Convert datetime
df["Datetime"] = pd.to_datetime(df["Datetime"])

# Extract date
df["Date"] = df["Datetime"].dt.date

# Calculate daily energy consumption in kWh
daily_data = (
    df.groupby("Date")["Global_active_power"]
    .sum()
    .reset_index()
)

daily_data["Energy_kWh"] = daily_data["Global_active_power"] / 60

daily_data["Date"] = pd.to_datetime(daily_data["Date"])

# Create date-based features
daily_data["Day"] = daily_data["Date"].dt.day
daily_data["Month"] = daily_data["Date"].dt.month
daily_data["DayOfWeek"] = daily_data["Date"].dt.day_of_week
daily_data["DayOfYear"] = daily_data["Date"].dt.day_of_year

# Create previous usage features
daily_data["Previous_Day"] = daily_data["Energy_kWh"].shift(1)
daily_data["Previous_Week"] = daily_data["Energy_kWh"].shift(7)

# Remove rows with missing lag values
daily_data = daily_data.dropna().reset_index(drop=True)

# Save daily dataset
daily_data.to_csv("dataset/daily_energy_data.csv", index=False)

# Select input and target
features = [
    "Day",
    "Month",
    "DayOfWeek",
    "DayOfYear",
    "Previous_Day",
    "Previous_Week"
]

X = daily_data[features]
y = daily_data["Energy_kWh"]

# Chronological train-test split
split_index = int(len(daily_data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Train Random Forest Model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("Model Training Completed!")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save trained model
joblib.dump(model, "models/energy_model.pkl")

print("Model Saved Successfully!")