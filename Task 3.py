import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix

# Load Dataset
df = pd.read_csv("bank.csv", sep=";")

# Convert all categorical columns to numeric
df = pd.get_dummies(df, drop_first=True)

# Target column
y = df["y_yes"]

# Features
X = df.drop("y_yes", axis=1)

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d")
plt.show()

# Decision Tree
plt.figure(figsize=(15,8))
plot_tree(model, filled=True)
plt.show()