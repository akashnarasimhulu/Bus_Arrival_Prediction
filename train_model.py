import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

csv_path = Path("bus_data.csv")
if not csv_path.exists():
    raise FileNotFoundError(
        "bus_data.csv not found. Please place the dataset in the project root or update train_model.py to point to the correct file."
    )

print(f"Loading dataset from {csv_path}")
data = pd.read_csv(csv_path)

if 'day_type' not in data.columns:
    raise KeyError(
        "Expected column 'day_type' not found in bus_data.csv. Check that the dataset has the correct schema."
    )

if data['day_type'].dtype == object:
    data['day_type'] = data['day_type'].map({'weekday': 0, 'weekend': 1})

if 'traffic' in data.columns and data['traffic'].dtype == object:
    data['traffic'] = data['traffic'].map({'low':0,'medium':3,'heavy':6})

# Features (inputs)
X = data[['route_id', 'stop_id', 'hour', 'day_type','traffic']]

# Target
y = data['arrival_delay']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# Save model
with open("bus_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model trained and saved")