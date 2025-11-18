# comparison.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

print("✅ Dataset loading...")

# Load dataset
df = pd.read_csv('./data/balanced_dopamine_dataset_600.csv')
print(f"✅ Dataset shape: {df.shape}\n")

# Drop irrelevant column
df.drop(columns=["User_ID"], inplace=True)

# Encode target and input categorical features
target_encoder = LabelEncoder()
df["category"] = target_encoder.fit_transform(df["category"])

categorical_cols = df.select_dtypes(include="object").columns.drop("Mood_After")
df[categorical_cols] = df[categorical_cols].apply(LabelEncoder().fit_transform)

# Features & target
X = df.drop(columns=["Mood_After", "category"])
y = df["category"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Support Vector Machine": SVC()
}

# Model evaluation loop
for name, model in models.items():
    print(f"\n🔍 {name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc}")
    print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))
