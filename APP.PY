from flask import Flask, render_template, request
import numpy as np
import joblib

# Create app FIRST
app = Flask(__name__)

# Load model + features
model = joblib.load("triage_model.pkl")
features_list = joblib.load("features.pkl")


# Home route
@app.route("/")
def home():
    return render_template("index.html")


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = request.form.to_dict()

        final_input = []

        for feature in features_list:
            value = float(input_data.get(feature, 0))
            final_input.append(value)

        final_input = np.array([final_input])

        prediction = model.predict(final_input)[0]

        return render_template(
            "index.html",
            prediction_text=f"Predicted Triage Level: {prediction}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )


# Run app
if __name__ == "__main__":
    app.run(debug=True)