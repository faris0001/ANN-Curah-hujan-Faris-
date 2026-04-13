from flask import Flask, render_template, request
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load model & scaler
model = load_model("model.h5", compile=False)
scaler = joblib.load("scaler.pkl")


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    tahun = None

    if request.method == "POST":
        tahun = int(request.form["tahun"])

        data = np.array([[tahun, 0]])
        data_scaled = scaler.transform(data)[:,0].reshape(-1,1)

        pred = model.predict(data_scaled)

        hasil = scaler.inverse_transform(
            np.column_stack((data_scaled[:,0], pred))
        )[0][1]

        prediction = round(float(hasil), 2)

    return render_template("index.html", prediction=prediction, tahun=tahun)

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)