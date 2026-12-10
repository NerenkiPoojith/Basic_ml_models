"""
Basic machine learning example.

Trains three simple models on the Iris flower dataset and compares them:
  1. Random Forest
  2. Logistic Regression
  3. K-Nearest Neighbors

It also draws two heatmaps (a heatmap is a chart, not a model):
  - how the flower measurements relate to each other
  - the mistakes made by the best model (confusion matrix)

Run:  python models.py
"""

import matplotlib

matplotlib.use("Agg")  # save charts to files instead of opening a window

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# 1. Load the data (150 flowers, 4 measurements each, 3 species)
iris = load_iris(as_frame=True)
X = iris.data
y = iris.target

# 2. Split it: 80% to train the models, 20% to test them
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Heatmap of how the measurements relate to each other
plt.figure(figsize=(6, 5))
sns.heatmap(X.corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Feature correlation heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=120)
plt.close()

# 4. The three models
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
}

# 5. Train each model and measure its accuracy on the test data
results = {}
predictions = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)
    results[name] = accuracy_score(y_test, predictions[name])

print("Accuracy on the test data")
print("-" * 32)
for name, accuracy in results.items():
    print(f"{name:<22}{accuracy:>8.1%}")

best = max(results, key=results.get)
print("-" * 32)
print(f"Best model: {best}")

# 6. Heatmap of the best model's right and wrong answers
plt.figure(figsize=(6, 5))
sns.heatmap(
    confusion_matrix(y_test, predictions[best]),
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
)
plt.xlabel("Predicted species")
plt.ylabel("Actual species")
plt.title(f"Confusion matrix: {best}")
plt.tight_layout()
plt.savefig("confusion_matrix_heatmap.png", dpi=120)
plt.close()

print("Saved correlation_heatmap.png and confusion_matrix_heatmap.png")
