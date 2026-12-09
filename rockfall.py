import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

data = pd.read_csv("seismic-bumps.csv")
data.columns = [c.strip().lower() for c in data.columns]
print("Columns:", list(data.columns))
print("Rows:", len(data), "| Hazardous events:", int(data["class"].sum()))

X = pd.get_dummies(data.drop(columns="class"))
y = data["class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# class_weight handles the rare hazardous events
model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"\nTest accuracy: {accuracy_score(y_test, pred) * 100:.1f}%\n")
print(classification_report(y_test, pred, target_names=["Non-hazardous", "Hazardous"]))

joblib.dump(model, "seismic_model.joblib")
print("Model saved")