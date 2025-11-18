import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, accuracy_score

# Load dataset
df = pd.read_csv("data/balanced_dopamine_dataset_600.csv")

# Drop columns that can cause leakage or are irrelevant
X = df.drop(columns=["User_ID", "Mood_After", "category"])
y = df["category"]

# Encode categorical columns
label_encoders = {}
for col in X.select_dtypes(include='object').columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Encode target variable
target_encoder = LabelEncoder()
y_encoded = target_encoder.fit_transform(y)

# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# LightGBM model training
model = LGBMClassifier(
    objective='multiclass',
    num_class=3,
    random_state=42,
    learning_rate=0.05,
    n_estimators=500,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8
)

model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=target_encoder.classes_)

print(f"✅ Accuracy: {accuracy:.4f}")
print("\nClassification Report:\n")
print(report)
