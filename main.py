# main.py
# Academic Readiness Prediction System
# Flask Web Interface

from flask import Flask, render_template, request
import joblib
import pandas as pd
import os
from datetime import datetime

# ── Setup Flask ───────────────────────────────────────────────
app = Flask(__name__)

# ── Load ML model ─────────────────────────────────────────────
model = joblib.load('model.pkl')

# ── Your manual formula ───────────────────────────────────────
def calculate_manual_score(attendance, assessment_avg, assignment_avg,
                            assignment_completion, lms_engagement,
                            practice_attempts, practice_accuracy,
                            previous_gpa, remedial,
                            late_assignments, missed_assessments):
    score = (
        0.20 * attendance +
        0.20 * assessment_avg +
        0.15 * assignment_avg +
        0.10 * assignment_completion +
        0.10 * lms_engagement +
        0.05 * practice_attempts +
        0.05 * practice_accuracy +
        0.05 * previous_gpa +
        0.05 * remedial -
        0.05 * late_assignments -
        0.05 * missed_assessments
    )
    return round(score, 2)

# ── Save result to CSV ────────────────────────────────────────
def save_result(name, roll, manual_score, prediction, probability):
    filename = 'results.csv'
    result = {
        'DateTime'     : datetime.now().strftime("%Y-%m-%d %H:%M"),
        'Student Name' : name,
        'Roll Number'  : roll,
        'Manual Score' : manual_score,
        'Prediction'   : prediction,
        'At Risk %'    : round(probability[0] * 100, 1),
        'Medium %'     : round(probability[1] * 100, 1),
        'High Ready %' : round(probability[2] * 100, 1),
    }
    df_result = pd.DataFrame([result])
    if os.path.exists(filename):
        df_result.to_csv(filename, mode='a', header=False, index=False)
    else:
        df_result.to_csv(filename, mode='w', header=True, index=False)

# ── Home page route ───────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')

# ── Predict route ─────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():

    # Get form data
    name                  = request.form['name']
    roll                  = request.form['roll']
    attendance            = float(request.form['attendance'])
    assessment_avg        = float(request.form['assessment_avg'])
    assignment_avg        = float(request.form['assignment_avg'])
    assignment_completion = float(request.form['assignment_completion'])
    lms_engagement        = float(request.form['lms_engagement'])
    practice_attempts     = float(request.form['practice_attempts'])
    practice_accuracy     = float(request.form['practice_accuracy'])
    previous_gpa          = float(request.form['previous_gpa'])
    remedial              = float(request.form['remedial'])
    late_assignments      = float(request.form['late_assignments'])
    missed_assessments    = float(request.form['missed_assessments'])
    absences              = int(request.form['absences'])
    studytime             = int(request.form['studytime'])
    failures              = int(request.form['failures'])
    G1                    = float(request.form['G1'])
    G2                    = float(request.form['G2'])
    Medu                  = int(request.form['Medu'])
    Fedu                  = int(request.form['Fedu'])
    health                = int(request.form['health'])
    goout                 = int(request.form['goout'])
    Dalc                  = int(request.form['Dalc'])

    # Calculate manual score
    manual_score = calculate_manual_score(
        attendance, assessment_avg, assignment_avg,
        assignment_completion, lms_engagement,
        practice_attempts, practice_accuracy,
        previous_gpa, remedial,
        late_assignments, missed_assessments
    )

    # Prepare ML input
    student_data = pd.DataFrame([[
        absences, studytime, failures, G1, G2,
        Medu, Fedu, health, goout, Dalc, manual_score
    ]], columns=[
        'absences', 'studytime', 'failures', 'G1', 'G2',
        'Medu', 'Fedu', 'health', 'goout', 'Dalc', 'manual_score'
    ])

    # Make prediction
    prediction  = model.predict(student_data)[0]
    probability = model.predict_proba(student_data)[0]

    # Prediction labels
    pred_text = ['AT RISK', 'MEDIUM', 'HIGH READY'][prediction]

    # CSS class and icon for result page
    pred_class = ['at-risk', 'medium', 'high-ready'][prediction]
    pred_icon  = ['🔴', '🟡', '🟢'][prediction]

    # Save to CSV
    save_result(name, roll, manual_score, pred_text, probability)

    # Send to result page
    return render_template('result.html',
        name            = name,
        roll            = roll,
        manual_score    = manual_score,
        prediction      = pred_text,
        prediction_class= pred_class,
        prediction_icon = pred_icon,
        at_risk         = round(probability[0] * 100, 1),
        medium          = round(probability[1] * 100, 1),
        high_ready      = round(probability[2] * 100, 1),
    )

# ── Run the app ───────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True)