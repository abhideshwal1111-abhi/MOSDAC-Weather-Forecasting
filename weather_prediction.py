
import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Step 1: Ask Dataset File Name

file_name = input("Enter CSV file name: ")

file_path = os.path.join("dataset", file_name)

if not os.path.exists(file_path):
    print("Dataset file not found! Please check file name.")
    exit()


# Step 2: Read Dataset

data = pd.read_csv(file_path)

print("\nDataset Loaded Successfully!")
print("Total Rows:", len(data))
print("Total Columns:", len(data.columns))


# Step 3: Select Input Features

features = [
    "RELATIVE_HUMIDITY1(% at 2m height)",
    "ATMOSPHERIC_PRESSURE(mbar) ",
    "WIND_SPEED1(m/s at 3m height) "
]

temperature_column = "AIR_TEMPERATURE1(°C at 2m height)"
rainfall_column = "RAINFALL(mm)"

# Convert required columns into numbers
for col in features + [temperature_column, rainfall_column]:
    data[col] = pd.to_numeric(data[col], errors="coerce")


# Step 4: Prepare Results Folder

os.makedirs("results", exist_ok=True)


# Step 5: Temperature Prediction

temp_data = data[features + [temperature_column]].dropna()

X_temp = temp_data[features]
y_temp = temp_data[temperature_column]

if len(temp_data) < 5:
    print("Not enough temperature records for prediction.")
else:
    split = int(len(temp_data) * 0.80)

    X_train = X_temp.iloc[:split]
    X_test = X_temp.iloc[split:]
    y_train = y_temp.iloc[:split]
    y_test = y_temp.iloc[split:]

    temp_model = LinearRegression()
    temp_model.fit(X_train, y_train)

    temp_predictions = temp_model.predict(X_test)

    print("\nTEMPERATURE MODEL ACCURACY")
    print("--------------------------")
    print("MAE:", round(mean_absolute_error(y_test, temp_predictions), 2), "°C")
    print("MSE:", round(mean_squared_error(y_test, temp_predictions), 2))
    print("R2 Score:", round(r2_score(y_test, temp_predictions), 2))

    # Temperature Graph
    plt.figure(figsize=(12, 5))
    plt.plot(y_test.values, label="Actual Temperature")
    plt.plot(temp_predictions, label="Predicted Temperature", linestyle="--")
    plt.title("Actual vs Predicted Temperature")
    plt.xlabel("Test Records")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/actual_vs_predicted_temperature.png")
    plt.show()

    # Next Day Temperature Estimate
    latest_temp = X_temp.iloc[[-1]]
    next_temp = temp_model.predict(latest_temp)

    print("\nNEXT DAY TEMPERATURE ESTIMATE")
    print("Estimated Temperature:", round(next_temp[0], 2), "°C")


# Step 6: Rainfall Prediction

rain_data = data[features + [rainfall_column]].dropna()

X_rain = rain_data[features]
y_rain = rain_data[rainfall_column]

if len(rain_data) < 5:
    print("\nNot enough rainfall records for prediction.")
else:
    split = int(len(rain_data) * 0.80)

    X_train_rain = X_rain.iloc[:split]
    X_test_rain = X_rain.iloc[split:]
    y_train_rain = y_rain.iloc[:split]
    y_test_rain = y_rain.iloc[split:]

    rain_model = LinearRegression()
    rain_model.fit(X_train_rain, y_train_rain)

    rain_predictions = rain_model.predict(X_test_rain)

    print("\nRAINFALL MODEL ACCURACY")
    print("-----------------------")
    print("MAE:", round(mean_absolute_error(y_test_rain, rain_predictions), 2), "mm")
    print("MSE:", round(mean_squared_error(y_test_rain, rain_predictions), 2))
    print("R2 Score:", round(r2_score(y_test_rain, rain_predictions), 2))

    # Rainfall Graph
    plt.figure(figsize=(12, 5))
    plt.plot(y_test_rain.values, label="Actual Rainfall")
    plt.plot(rain_predictions, label="Predicted Rainfall", linestyle="--")
    plt.title("Actual vs Predicted Rainfall")
    plt.xlabel("Test Records")
    plt.ylabel("Rainfall (mm)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/actual_vs_predicted_rainfall.png")
    plt.show()

    # Next Day Rainfall Estimate
    latest_rain = X_rain.iloc[[-1]]
    next_rain = rain_model.predict(latest_rain)

    print("\nNEXT DAY RAINFALL ESTIMATE")
    print("Estimated Rainfall:", round(max(0, next_rain[0]), 2), "mm")


# Step 7: Show Next Date

if "Date" in data.columns:
    dates = pd.to_datetime(data["Date"], errors="coerce").dropna()
    if not dates.empty:
        next_date = dates.max() + pd.Timedelta(days=1)
        print("\nNext Date:", next_date.strftime("%d %B %Y"))

print("\nProject Completed Successfully!")

