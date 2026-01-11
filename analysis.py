import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ---------------------------
# Load Dataset
# ---------------------------
df = pd.read_csv("energy_consumption.csv")

# Combine Date and Time into one Datetime column
df['Datetime'] = pd.to_datetime(df['TxnDate'] + " " + df['TxnTime'])

# Sort by time
df = df.sort_values('Datetime')

# Keep only required columns
df = df[['Datetime', 'Consumption']]
df = df.dropna()

# ---------------------------
# 1. Rolling Load Analysis
# ---------------------------
df['Rolling_Mean'] = df['Consumption'].rolling(window=24).mean()
df['Rolling_Std'] = df['Consumption'].rolling(window=24).std()

# ---------------------------
# 2. Peak Load Detection
# ---------------------------
peak_threshold = df['Consumption'].mean() + df['Consumption'].std()
df['Peak'] = df['Consumption'] > peak_threshold

# ---------------------------
# 3. Anomaly Detection (Z-Score)
# ---------------------------
df['z_score'] = (df['Consumption'] - df['Consumption'].mean()) / df['Consumption'].std()
df['Anomaly'] = df['z_score'].abs() > 2

# ---------------------------
# 4. Daily Energy Efficiency Score
# ---------------------------
daily = df.resample('D', on='Datetime').mean()

daily['Efficiency_Score'] = 100 - (daily['Consumption'] / daily['Consumption'].max()) * 40

# ---------------------------
# 5. AI Load Forecasting (Linear Regression)
# ---------------------------
df['time_index'] = np.arange(len(df))

X = df[['time_index']]
y = df['Consumption']

model = LinearRegression()
model.fit(X, y)

# Predict next 24 hours
future = np.array([[len(df) + i] for i in range(24)])
forecast = model.predict(future)

# ---------------------------
# 6. Visualization
# ---------------------------

plt.figure(figsize=(12,6))
plt.plot(df['Datetime'], df['Consumption'], label="Energy Load")
plt.plot(df['Datetime'], df['Rolling_Mean'], label="Rolling Average")
plt.scatter(df[df['Anomaly']]['Datetime'],
            df[df['Anomaly']]['Consumption'],
            color='red', label="Anomaly")
plt.legend()
plt.title("Smart Grid Energy Consumption Analysis")
plt.xlabel("Time")
plt.ylabel("Energy Consumption")
plt.show()

# Forecast Plot
plt.figure(figsize=(6,4))
plt.plot(forecast)
plt.title("Next 24 Hour Energy Demand Forecast")
plt.xlabel("Hour")
plt.ylabel("Predicted Consumption")
plt.show()

# ---------------------------
# 7. Final Output
# ---------------------------
print("AI-Driven Smart Energy Load Analysis Completed Successfully")
print("Average Daily Efficiency Score:", daily['Efficiency_Score'].mean())

# Save the processed data to a new CSV file
df.to_csv("processed_energy_consumption.csv", index=False)