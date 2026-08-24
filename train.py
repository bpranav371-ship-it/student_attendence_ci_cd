import pandas as pd
import sys, pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 1. Load mock data (Replace with your actual placement CSV)
df = pd.DataFrame({'cgpa':[8, 9, 7, 5, 6, 8, 9, 4, 7, 8], 'coding':[90, 80, 75, 40, 50, 85, 95, 30, 60, 80], 'placed':[1, 1, 1, 0, 0, 1, 1, 0, 0, 1]})

# Condition 1: Fail on missing/invalid data
if df.isnull().values.any():
    print("Pipeline Failed: Missing data detected.")
    sys.exit(1)

X, y = df[['cgpa', 'coding']], df['placed']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
acc = accuracy_score(y_test, model.predict(X_test))

# Condition 3: Fail if accuracy < 80%
if acc < 0.80:
    print(f"Pipeline Failed: Accuracy ({acc}) is below 80%.")
    sys.exit(1)

# Generate required model file
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)