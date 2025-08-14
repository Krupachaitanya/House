from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
with open("house_price_model.pkl", "rb") as file:
    model = pickle.load(file)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    if request.method == "POST":
        try:
            # Get form data
            features = [
                float(request.form["feature1"]),
                float(request.form["feature2"]),
                float(request.form["feature3"])
                # Add more features based on your model
            ]
            final_features = np.array(features).reshape(1, -1)

            # Predict
            prediction = model.predict(final_features)[0]
        except Exception as e:
            prediction = f"Error: {e}"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
