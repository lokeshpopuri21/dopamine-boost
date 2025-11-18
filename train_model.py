import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# Load data
df = pd.read_csv("data/balanced_dopamine_dataset_600.csv")

# Remove leakage
leakage_cols = ['Mood_After', 'Energy_Level_After', 'Focus_Level_After', 'Rating']
df.drop(columns=leakage_cols, inplace=True)

# Encode features
categorical_cols = df.select_dtypes(include='object').columns.tolist()
categorical_cols.remove('category')

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Encode target
target_encoder = LabelEncoder()
df['category'] = target_encoder.fit_transform(df['category'])

# Split data
X = df.drop(columns=['User_ID', 'category'])
y = df['category']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train and evaluate
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))
