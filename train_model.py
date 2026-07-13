import pandas as pd
import random
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# ==================================
# Step 1: Create Weather Dataset
# ==================================

data = []

weather_list = [
    "Sunny",
    "Cloudy",
    "Rain"
]


for i in range(1000):

    temperature = random.randint(20, 38)
    humidity = random.randint(40, 95)
    pressure = random.randint(995, 1020)
    wind_speed = random.randint(1, 20)
    cloud_cover = random.randint(0, 100)
    rain = random.randint(0, 1)

    weather = random.choice(weather_list)


    if rain == 1:
        next_weather = "Rain"

    elif cloud_cover > 70:
        next_weather = "Cloudy"

    else:
        next_weather = "Sunny"


    data.append([
        temperature,
        humidity,
        pressure,
        wind_speed,
        cloud_cover,
        rain,
        weather,
        next_weather
    ])



# ==================================
# Step 2: DataFrame Create
# ==================================

df = pd.DataFrame(
    data,
    columns=[
        "Temperature",
        "Humidity",
        "Pressure",
        "Wind_Speed",
        "Cloud_Cover",
        "Rain",
        "Weather",
        "Next_30_Minute"
    ]
)



# Save Dataset

df.to_csv(
    "dataset/weather.csv",
    index=False
)


print("Dataset Created Successfully!")



# ==================================
# Step 3: Encoding
# ==================================

encoder = LabelEncoder()


df["Weather"] = encoder.fit_transform(
    df["Weather"]
)


df["Next_30_Minute"] = encoder.fit_transform(
    df["Next_30_Minute"]
)



# ==================================
# Step 4: Features and Target
# ==================================

X = df[
    [
        "Temperature",
        "Humidity",
        "Pressure",
        "Wind_Speed",
        "Cloud_Cover",
        "Rain",
        "Weather"
    ]
]


y = df["Next_30_Minute"]



# ==================================
# Step 5: Train Test Split
# ==================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



# ==================================
# Step 6: Scaling
# ==================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)



# ==================================
# Step 7: Random Forest Model
# ==================================

rf_model = RandomForestClassifier()

rf_model.fit(
    X_train,
    y_train
)


rf_result = rf_model.predict(
    X_test
)


rf_accuracy = accuracy_score(
    y_test,
    rf_result
)


print(
    "Random Forest Accuracy:",
    rf_accuracy
)



# ==================================
# Step 8: SVM Model
# ==================================

svm_model = SVC()

svm_model.fit(
    X_train,
    y_train
)


svm_result = svm_model.predict(
    X_test
)


svm_accuracy = accuracy_score(
    y_test,
    svm_result
)


print(
    "SVM Accuracy:",
    svm_accuracy
)



# ==================================
# Step 9: ANN Model
# ==================================

ann_model = Sequential()


ann_model.add(
    Dense(
        16,
        activation="relu",
        input_shape=(7,)
    )
)


ann_model.add(
    Dense(
        8,
        activation="relu"
    )
)


ann_model.add(
    Dense(
        3,
        activation="softmax"
    )
)



ann_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)



ann_model.fit(
    X_train,
    y_train,
    epochs=20,
    verbose=0
)



ann_accuracy = ann_model.evaluate(
    X_test,
    y_test,
    verbose=0
)


print(
    "ANN Accuracy:",
    ann_accuracy[1]
)



# ==================================
# Step 10: Save All Models
# ==================================

joblib.dump(
    rf_model,
    "random_forest.pkl"
)


joblib.dump(
    svm_model,
    "svm.pkl"
)


joblib.dump(
    scaler,
    "scaler.pkl"
)


joblib.dump(
    encoder,
    "encoder.pkl"
)


ann_model.save(
    "ann_model.keras"
)



print(
    "All Models Saved Successfully!"
)