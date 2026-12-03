# Import libraries
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn import metrics

# Load dataset
df = pd.read_csv("dataset.csv")

# Features and target
X = df[['Age', 'Salary']]
y = df['Buy']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

# Create model (controlled depth to avoid overfitting)
model = DecisionTreeClassifier(max_depth=4)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = metrics.accuracy_score(y_test, y_pred)
print("Test Accuracy:", accuracy)

# Cross-validation
cv_scores = cross_val_score(model, X, y, cv=5)
print("Cross-validation Accuracy:", cv_scores.mean())

# Confusion matrix
from sklearn.metrics import confusion_matrix
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Test with new data
new_data = pd.DataFrame([[30, 40000]], columns=['Age', 'Salary'])
prediction = model.predict(new_data)

print("Prediction (0=No, 1=Yes):", prediction[0])