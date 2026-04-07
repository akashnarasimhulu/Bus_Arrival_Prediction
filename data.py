import pandas as pd
import numpy as np

rows = 1200

data = {
    "bus_id": np.random.randint(1, 5, rows),
    "timestamp": pd.date_range(start="2024-01-01", periods=rows, freq="T"),
    "latitude": np.random.uniform(12.90, 13.10, rows),
    "longitude": np.random.uniform(77.50, 77.70, rows),
    "speed": np.random.uniform(10, 50, rows),
    "route_id": np.random.randint(1, 3, rows),
    "stop_id": np.random.randint(1, 20, rows),
    "distance_to_stop": np.random.uniform(0.1, 5, rows),
}

df = pd.DataFrame(data)

# Create target (arrival time in minutes)
df["arrival_time"] = df["distance_to_stop"] / df["speed"] * 60

df.to_csv("bus_data_large.csv", index=False)

print("Dataset created!")
