import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

df = pd.read_csv("train.csv")


# =========================
# DATA CLEANING
# =========================

# Replace -1 with NaN
df["pain_score"] = df["pain_score"].replace(-1, np.nan)

# Fill missing values
df = df.fillna(df.median(numeric_only=True))


# =========================
# ENCODE CATEGORICAL
# =========================
cat_cols = df.select_dtypes(include=["object", "string"]).columns

le = LabelEncoder()

for col in cat_cols:
    if col != "patient_id":
        df[col] = le.fit_transform(df[col].astype(str))


# =========================
# TARGET
# =========================
y = df["triage_acuity"]


# =========================
# FEATURE SELECTION
# =========================

# Correlation with target
corr = df.drop(["patient_id"], axis=1)\
         .corr(numeric_only=True)["triage_acuity"]\
         .drop("triage_acuity")

# Method 1: All features
X_all = df.drop(["triage_acuity", "patient_id"], axis=1)

# Method 2: Correlation-based
important_features = corr[abs(corr) > 0.05].index.tolist()
X_selected = df[important_features]

# Method 3: Top 10 features
top_features = corr.abs().sort_values(ascending=False).head(10).index.tolist()
X_top = df[top_features]


# =========================
# MODELS
# =========================
models = {
    "Logistic Regression": LogisticRegression(max_iter=3000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier()
}

datasets = {
    "All Features": X_all,
    "Selected Features": X_selected,
    "Top Features": X_top
}


# =========================
# TRAIN + EVALUATE
# =========================
for data_name, X_data in datasets.items():
    
    print(f"\n\n########## {data_name} ##########")
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_data, y, test_size=0.2, random_state=42
    )
    
    for model_name, model in models.items():
        
        # Logistic Regression needs scaling
        if model_name == "Logistic Regression":
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_val_scaled)
        
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
        
        acc = accuracy_score(y_val, y_pred)
        
        print(f"{model_name}: {round(acc, 4)}")
        
        from sklearn.ensemble import GradientBoostingClassifier

best_model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)

best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_val)

print("Tuned Accuracy:", accuracy_score(y_val, y_pred))

best_model = GradientBoostingClassifier()

best_model.fit(X_train, y_train)

y_pred = best_model.predict(X_val)

print("Final Accuracy:", accuracy_score(y_val, y_pred))

# Train final model on the four deployed clinical features only
input_features = ["age", "heart_rate", "systolic_bp", "spo2"]
final_X = df[input_features]

X_train, X_val, y_train, y_val = train_test_split(
    final_X, y, test_size=0.2, random_state=42
)

best_model = GradientBoostingClassifier()
best_model.fit(X_train, y_train)

joblib.dump(best_model, "triage_model.pkl")

# Save feature list used by the web app
joblib.dump(input_features, "features.pkl")

print("Model and features saved!")