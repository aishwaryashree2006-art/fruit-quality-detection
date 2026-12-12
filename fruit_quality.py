"""
Fruit Quality Classification - Random Forest Demo

IMPORTANT:
The CSV in this project is a small synthetic teaching dataset.
It is not a real-world fruit inspection dataset and results are for demonstration only.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Load the sample dataset
data = pd.read_csv("fruit_quality_sample.csv")

# Select input features and target label
X = data[["sweetness", "firmness", "spots", "days_after_harvest"]]
y = data["quality"]

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# Train the Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate the model
predictions = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Predict quality for one example fruit
new_fruit = pd.DataFrame([{
    "sweetness": 8.0,
    "firmness": 7.6,
    "spots": 0.9,
    "days_after_harvest": 1.0
}])
print("Predicted fruit quality:", model.predict(new_fruit)[0])
