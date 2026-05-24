import pandas as pd
import numpy as np
import warnings
import pickle as pick
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("internet_data_900k_rows.csv")

# Tampilkan data awal
print(df.head())

# Cek data
print(df.columns)
print(df.isnull().sum())
print(df.info())

# Handle missing value
df['Ping_latency'] = df['Ping_latency'].fillna(df['Ping_latency'].mean())
df = df.dropna()

print(df)

# Split fitur dan target
X = df.drop("Is_Down", axis=1)
y = df["Is_Down"]

print("Berhasil split fitur")

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

print("Data berhasil di train")

# Training model
logmodel = LogisticRegression(max_iter=1000)
logmodel.fit(X_train, y_train)

print("Model berhasil ditraining")

# Prediksi
prediksi = logmodel.predict(X_test)

print(prediksi)

# Save model
with open("model.pkl", "wb") as f:
    pick.dump(logmodel, f)

print("Model berhasil disimpan ke model.pkl")

# Load model
with open("model.pkl", "rb") as f:
    model = pick.load(f)

print("Model berhasil di-load")

# Accuracy
acc = accuracy_score(y_test, prediksi)

print("Accuracy:", acc)