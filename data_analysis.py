
import pandas as pd
import matplotlib.pyplot as plt
import os

# Step 1: Show Dataset Files

print("Available Dataset Files:")
files = [f for f in os.listdir("dataset") if f.lower().endswith(".csv")]

for file in files:
    print(file)

# Step 2: Ask Dataset File Name

file_name = input("\nEnter CSV file name: ")
file_path = os.path.join("dataset", file_name)

if not os.path.exists(file_path):
    print("File not found! Please check the file name.")
    exit()

# Step 3: Load Dataset

data = pd.read_csv(file_path)

print("\nDataset Loaded Successfully!")
print("Total Rows:", data.shape[0])
print("Total Columns:", data.shape[1])

# Step 4: Show Column Names

print("\nColumn Names:")
print(data.columns.tolist())

# Step 5: Show First 5 Records

print("\nFirst 5 Records:")
print(data.head())

# Step 6: Check Missing Values

print("\nMissing Values:")
print(data.isnull().sum())

# Step 7: Convert Important Columns into Numbers

temperature = "AIR_TEMPERATURE1(°C at 2m height)"
humidity = "RELATIVE_HUMIDITY1(% at 2m height)"
rainfall = "RAINFALL(mm)"

for col in [temperature, humidity, rainfall]:
    data[col] = pd.to_numeric(data[col], errors="coerce")

# Step 8: Temperature Information

print("\nTemperature Information:")
print(data[temperature].describe())

# Step 9: Humidity Information

print("\nHumidity Information:")
print(data[humidity].describe())

# Step 10: Rainfall Information

print("\nRainfall Information:")
print(data[rainfall].describe())

# Step 11: Create Date and Time

data["DateTime"] = pd.to_datetime(
    data["DATE(IST)"].astype(str) + " " +
    data["TIME(IST)"].astype(str),
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

data = data.dropna(subset=["DateTime"])
data = data.sort_values("DateTime")

# Step 12: Create Results Folder

os.makedirs("results", exist_ok=True)

# Step 13: Rainfall Graph

plt.figure(figsize=(12, 5))
plt.plot(data["DateTime"], data[rainfall], marker="o", markersize=2)

plt.title("Rainfall Variation")
plt.xlabel("Date and Time")
plt.ylabel("Rainfall (mm)")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig("results/rainfall_graph.png")
plt.show()

# Step 14: Temperature Graph

plt.figure(figsize=(12, 5))
plt.plot(data["DateTime"], data[temperature], color="red")

plt.title("Temperature Variation")
plt.xlabel("Date and Time")
plt.ylabel("Temperature (°C)")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig("results/temperature_graph.png")
plt.show()

# Step 15: Humidity Graph

plt.figure(figsize=(12, 5))
plt.plot(data["DateTime"], data[humidity], color="blue")

plt.title("Humidity Variation")
plt.xlabel("Date and Time")
plt.ylabel("Relative Humidity (%)")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig("results/humidity_graph.png")
plt.show()

print("\nAll Analysis and Graphs Completed Successfully!")

