import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import joblib

data = {
    "Tahun": [2015,2016,2017,2018,2019,2020,2021,2022,2023,2024],
    "CurahHujan": [365,610,930.5,466,463,535,487,661,340,425]
}

df = pd.DataFrame(data)

scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df)

X = df_scaled[:,0].reshape(-1,1)
Y = df_scaled[:,1]

model = Sequential([
    Dense(10, activation='relu', input_shape=(1,)),
    Dense(10, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X, Y, epochs=200)

model.save("model.keras")
joblib.dump(scaler, "scaler.pkl")

print("Model berhasil dibuat!")