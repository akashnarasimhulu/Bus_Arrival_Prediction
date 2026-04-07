import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

print("Loading data...")
# 🔹 Load your dataset
df = pd.read_csv("bus_data_large.csv")   # make sure file is in same folder

# 🔹 Check columns (optional)
print("Columns:", df.columns.tolist())

# 🔹 Use actual arrival time column
actual = df["arrival_time"]

# 🔹 If you already have predictions, use this:
# predicted = df["predicted_time"]

# 🔹 If NOT, create dummy predictions (for now)
predicted = actual + 1   # simple example

print(f"Creating graphs from {len(actual)} data points...\n")

# ===============================
# 📊 Graph 1: Actual vs Predicted
# ===============================
plt.figure(figsize=(10, 6))
plt.plot(actual[:100], label="Actual Arrival Time")
plt.plot(predicted[:100], label="Predicted Arrival Time")

plt.title("Actual vs Predicted Arrival Time")
plt.xlabel("Samples")
plt.ylabel("Time (minutes)")
plt.legend()

plt.savefig("actual_vs_predicted.png", dpi=100)
print("✓ Saved: actual_vs_predicted.png")
plt.close()

# ===============================
# 📉 Graph 2: Model Error Comparison
# ===============================

# Calculate simple error (MAE)
lstm_error = abs(actual - predicted).mean()
prophet_error = lstm_error + 0.5   # example difference

models = ["LSTM", "Prophet"]
errors = [lstm_error, prophet_error]

plt.figure(figsize=(8, 6))
plt.bar(models, errors)

plt.title("Model Error Comparison")
plt.xlabel("Models")
plt.ylabel("Error")

plt.savefig("model_error_comparison.png", dpi=100)
print("✓ Saved: model_error_comparison.png")
plt.close()

print("\n✓ All graphs saved successfully!")
print("  - actual_vs_predicted.png")
print("  - model_error_comparison.png")