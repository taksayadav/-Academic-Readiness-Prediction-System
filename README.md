# Academic Readiness Prediction System

A BTech Minor Project that combines a rule-based scoring
formula with a Machine Learning model to predict student
academic readiness and risk levels.

---

## What This Project Does

- Takes real student data as input
- Calculates a Manual Readiness Score using a weighted formula
- Uses a trained ML model to predict student risk category
- Supports multiple students in one session
- Validates all inputs to prevent errors
- Auto saves all results to results.csv report
- Output: AT RISK / MEDIUM / HIGH READY

---

## Project Structure
Academic_Readiness_Project/
├── main.py          → Run this to predict students
├── ml_model.py      → Trains and saves the ML model
├── dataset.csv      → Student training dataset (UCI)
├── model.pkl        → Saved trained ML model
├── results.csv      → Auto generated prediction report
├── requirements.txt → Python libraries needed
└── README.md        → This file

---

## Manual Readiness Formula

The system uses this weighted formula:

| Parameter             | Weight |
|-----------------------|--------|
| Attendance            | +20%   |
| Assessment Average    | +20%   |
| Assignment Average    | +15%   |
| Assignment Completion | +10%   |
| LMS Engagement        | +10%   |
| Practice Attempts     |  +5%   |
| Practice Accuracy     |  +5%   |
| Previous GPA          |  +5%   |
| Remedial Classes      |  +5%   |
| Late Assignments      |  -5%   |
| Missed Assessments    |  -5%   |

---

## ML Model Details

- Algorithm    : Random Forest Classifier
- Training Data: 316 students
- Testing Data : 79 students
- Accuracy     : 84.8%
- Features     : 11 (including manual readiness score)
- Trees        : 100

---

## Risk Categories

| Category    | Criteria          |
|-------------|-------------------|
| High Ready  | Final Grade >= 14 |
| Medium      | Final Grade >= 10 |
| At Risk     | Final Grade < 10  |

---

## How to Run

### Step 1 — Install libraries
pip install -r requirements.txt

### Step 2 — Train the model (only once)
py ml_model.py

### Step 3 — Run the prediction system
py main.py

### Step 4 — Using the system
→ Enter student name and roll number
→ Enter all student details
→ See prediction result instantly
→ Type "yes" to add another student
→ Type "no" to see full session summary
→ All results auto saved to results.csv

---

## Features

- Rule based weighted formula (11 parameters)
- Machine Learning prediction (Random Forest)
- Manual score used as ML feature
- Input validation (no crashes on wrong input)
- Multiple students in one session
- Session summary table at the end
- Auto CSV report generation

---

## Dataset

- Source   : UCI Machine Learning Repository
- Dataset  : Student Performance Data Set
- Students : 395
- Columns  : 33
- File     : student-mat.csv (renamed to dataset.csv)

---

## Tech Stack

- Language  : Python 3.14
- Libraries : Pandas, Scikit-learn, Joblib, NumPy

---

## Project By

- Name    : Taksa Yadav
- Course  : BTech CSE
- College : Amity University Punjab