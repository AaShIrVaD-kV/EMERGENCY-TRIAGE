# Emergency Triage Predictor

## 1. Problem Statement

This project builds a machine learning-based emergency triage predictor that estimates the triage acuity level for incoming patients using their vital signs and clinical features. The goal is to provide a quick, data-driven assessment that helps prioritize patient care in an emergency setting.

## 2. Algorithms Used

The model development process explores multiple supervised learning methods:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier

The final deployed model is a `GradientBoostingClassifier` saved in `triage_model.pkl`.

## 3. Feature Selection and Its Reason

Feature selection is performed using a correlation-based approach.

- The dataset is first cleaned and encoded.
- Numeric features are correlated with the target variable `triage_acuity`.
- Features with an absolute correlation greater than `0.05` are kept in `important_features`.

Reasoning:

- This method keeps only features that show a measurable relationship with triage acuity.
- It reduces noise and improves model focus on the most informative inputs.
- The selected feature list is saved to `features.pkl` and used by the Flask app.

## 4. Min and Max Values

The web app enforces sensible input ranges for the four clinical fields:

- `age`: 0 to 120
- `heart_rate`: 30 to 220
- `systolic_bp`: 60 to 250
- `spo2`: 50 to 100

These limits are chosen to reflect valid clinical ranges and prevent invalid patient input.

## 5. Range of Different Levels

The target label `triage_acuity` is modeled as an ordinal level with the following range:

- `1` to `5`

A lower number corresponds to higher urgency and more critical triage status, while a higher number indicates lower urgency.

---

## Additional Notes

- `APP.PY` hosts a Flask web front end at `/predict`.
- The user interface is defined in `TEMPLATES/INDEX.html`.
- Training and model evaluation are handled in `MODEL.PY`.
- Dataset source: `train.csv`.

## Input Range → Predicted Triage Level

This table summarizes the approximate feature ranges linked to each predicted triage level based on EDA:

| Level | Age | Heart Rate | Blood Pressure | SPO2 | Predicted Level |
| --- | --- | --- | --- | --- | --- |
| 1 | 1–94 | 90–160 bpm | 60–150 mm Hg | 60–95% | 1 |
| 2 | 1–94 | 80–140 bpm | 75–175 mm Hg | 85–99% | 2 |
| 3 | 1–94 | 70–115 bpm | 98–155 mm Hg | 92–100% | 3 |
| 4 | 1–94 | 65–100 bpm | 109–160 mm Hg | 95–100% | 4 |
| 5 | 1–94 | 63–92 bpm | 107–150 mm Hg | 98–100% | 5 |

> These ranges are approximate and based on EDA. Final predictions are made using a machine learning model.

