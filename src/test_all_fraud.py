import pandas as pd
import numpy as np
import joblib

# Load models
knn = joblib.load('models/knn_model.pkl')
rf = joblib.load('models/random_forest_model.pkl')
scaler = joblib.load('models/scaler.pkl')

df = pd.read_csv('data/creditcard.csv')
fraud = df[df['Class'] == 1]

print(f"Testing {len(fraud)} fraud cases...\n")

detected_knn = 0
detected_rf = 0

for i in range(len(fraud)):
    # Get V1-V28 + Amount (29 features) - exclude Time and Class
    sample = fraud.iloc[i].values[1:-1].reshape(1, -1)
    
    scaled = scaler.transform(sample)
    
    knn_pred = knn.predict(scaled)[0]
    rf_pred = rf.predict(scaled)[0]
    
    if knn_pred == 1:
        detected_knn += 1
    if rf_pred == 1:
        detected_rf += 1

print(f"KNN detected: {detected_knn}/{len(fraud)} fraud cases ({detected_knn/len(fraud)*100:.1f}%)")
print(f"Random Forest detected: {detected_rf}/{len(fraud)} fraud cases ({detected_rf/len(fraud)*100:.1f}%)")