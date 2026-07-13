from flask import Flask, render_template, request
import joblib
import numpy as np
import requests

from tensorflow.keras.models import load_model

from config import API_KEY



app = Flask(__name__)



# ==========================
# Load Machine Learning Model
# ==========================

rf_model = joblib.load("random_forest.pkl")

svm_model = joblib.load("svm.pkl")

scaler = joblib.load("scaler.pkl")

encoder = joblib.load("encoder.pkl")

ann_model = load_model("ann_model.keras")





# ==========================
# Home Page
# ==========================

@app.route("/")
def home():

    return render_template("index.html")






# ==========================
# Weather Prediction
# ==========================

@app.route("/predict", methods=["POST"])
def predict():


    location = request.form["location"]



    # ==========================
    # Get Real Weather Data
    # ==========================


    url = f"https://api.openweathermap.org/data/2.5/weather?q={location}&appid={API_KEY}&units=metric"



    response = requests.get(url)



    data = response.json()



    if response.status_code != 200:

        return f"""

        <script>

        alert("Location Not Found. Please Enter Correct City Name");

        window.location.href="/";

        </script>

        """




    temperature = data["main"]["temp"]

    humidity = data["main"]["humidity"]

    pressure = data["main"]["pressure"]

    wind_speed = data["wind"]["speed"]


    current_weather = data["weather"][0]["main"]





    # ==========================
    # Prepare ML Input
    # ==========================


    cloud_cover = 50

    rain = 0

    weather = 1



    input_data = np.array([

        [

        temperature,

        humidity,

        pressure,

        wind_speed,

        cloud_cover,

        rain,

        weather

        ]

    ])




    input_data = scaler.transform(input_data)




    # Random Forest Prediction

    prediction = rf_model.predict(input_data)



    result = encoder.inverse_transform(prediction)[0]






    # ==========================
    # Popup Result
    # ==========================


    return f"""

    <script>


    alert(

    "Location: {location}\\n\\n"

    + "Current Weather: {current_weather}\\n"

    + "Temperature: {temperature} °C\\n"

    + "Humidity: {humidity}%\\n\\n"

    + "After 30 Minutes Weather: {result}\\n\\n"

    + "Important Notice: Take umbrella if rain is possible"

    );


    window.location.href="/";


    </script>

    """







if __name__ == "__main__":
    import os

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )