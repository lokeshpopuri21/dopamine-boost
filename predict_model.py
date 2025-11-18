import joblib
import pandas as pd

# Load model
model = joblib.load('../models/random_forest_model.pkl')

# Example user input
input_data = pd.DataFrame([{
    "age": 25,
    "time_of_day": "evening",
    "stress_level": "high",
    "focus_level": "low"
}])

# Encode input
input_data = pd.get_dummies(input_data)

# Align input with model
model_features = joblib.load('../models/random_forest_model.pkl').feature_names_in_
for col in model_features:
    if col not in input_data.columns:
        input_data[col] = 0
input_data = input_data[model_features]

# Predict
prediction = model.predict(input_data)
print("Predicted Mood Playlist:", prediction[0])
