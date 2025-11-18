import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# Step 1: Load your dataset
df = pd.read_csv('../data/sample.csv')

# Step 2: Separate features and label
X = df.drop('label', axis=1)
y = df['label']

# Step 3: Encode categorical data
X = pd.get_dummies(X)

# Step 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Train the model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 6: Predict
y_pred = model.predict(X_test)

# Step 7: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

# Step 8: Output results
print("✅ Model trained successfully!")
print(f"🎯 Accuracy: {accuracy * 100:.2f}%")
print("\n📊 Classification Report:")
print(report)

# Step 9: Save model (optional)
os.makedirs('../models', exist_ok=True)
joblib.dump(model, '../models/random_forest_model.pkl')
