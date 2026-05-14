from flask import Flask, request, jsonify
import joblib
import numpy as np

model = joblib.load("pcos_random_forest_model.pkl")

app = Flask(__name__)

@app.route("/", methods=["GET"])
def home():
    return "ML Service Running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        X = np.array([[ 
            float(data["BMI"]),
            float(data["Cycle_length"]),
            float(data["FSH"]),
            float(data["LH"]),
            float(data["FSH_LH"]),
            float(data["AMH"]),
            int(data["Follicle_No_L"]),
            int(data["Follicle_No_R"]),
            float(data["Endometrium"])
        ]])

        prob = model.predict_proba(X)[0][1]
        detected = model.predict(X)[0]

        return jsonify({
            "pcos_probability": round(float(prob), 4),
            "pcos_detected": int(detected)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)