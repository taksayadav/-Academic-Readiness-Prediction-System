# ml_model.py
# Step 6: Save the trained model to a file

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ── Load dataset ──────────────────────────────────────────────
df = pd.read_csv('dataset.csv', sep=';')

# ── Your Manual Formula ───────────────────────────────────────
def calculate_manual_score(row):
    attendance = max(0, 100 - (row['absences'] * 5))
    assessment_avg = ((row['G1'] + row['G2']) / 2) * 5
    assignment_avg = (row['studytime'] / 4) * 100
    assignment_completion = max(0, 100 - (row['failures'] * 25))
    lms_engagement = (row['studytime'] / 4) * 100
    previous_gpa = row['G1'] * 5
    practice_attempts = max(0, 100 - (row['goout'] * 15))
    practice_accuracy = (row['health'] / 5) * 100
    remedial = ((row['Medu'] + row['Fedu']) / 8) * 100
    late_assignments = row['Dalc'] * 20
    missed_assessments = min(100, row['absences'] * 3)

    score = (
        0.20 * attendance +
        0.20 * assessment_avg +
        0.15 * assignment_avg +
        0.10 * assignment_completion +
        0.10 * lms_engagement +
        0.05 * previous_gpa +
        0.05 * practice_attempts +
        0.05 * practice_accuracy +
        0.05 * remedial -
        0.05 * late_assignments -
        0.05 * missed_assessments
    )
    return round(score, 2)

df['manual_score'] = df.apply(calculate_manual_score, axis=1)

# ── Select features ───────────────────────────────────────────
features = [
    'absences',
    'studytime',
    'failures',
    'G1',
    'G2',
    'Medu',
    'Fedu',
    'health',
    'goout',
    'Dalc',
    'manual_score',
]
X = df[features]

# ── Create labels (y) ─────────────────────────────────────────
def grade_to_label(grade):
    if grade >= 14:
        return 2   # High Readiness
    elif grade >= 10:
        return 1   # Medium Readiness
    else:
        return 0   # At Risk

y = df['G3'].apply(grade_to_label)

# ── Split data ────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Train the model ───────────────────────────────────────────
print("⏳ Training model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("✅ Model trained!")

# ── Test accuracy ─────────────────────────────────────────────
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n=== Accuracy: {accuracy * 100:.1f}% ===")

# ── Save the model to a file ──────────────────────────────────
joblib.dump(model, 'model.pkl')
print("\n✅ Model saved to model.pkl!")

# ── Test loading it back ──────────────────────────────────────
loaded_model = joblib.load('model.pkl')
print("✅ Model loaded back successfully!")

# ── Make a test prediction ────────────────────────────────────
# Test with one sample student from test set
sample = X_test.iloc[0:1]
prediction = loaded_model.predict(sample)
labels = {0: 'At Risk', 1: 'Medium', 2: 'High Ready'}

print(f"\n=== Sample Prediction Test ===")
print(f"Student data:  {sample.values[0].tolist()}")
print(f"Prediction:    {labels[prediction[0]]}")
print(f"Actual:        {labels[y_test.iloc[0]]}")

print("\n🎉 Model is saved and ready to use in main.py!")