import pandas as pd
import numpy as np

df = pd.read_csv('data/creditcard.csv')
fraud = df[df['Class'] == 1]

print(f"Testing first 10 fraud cases:\n")

for i in range(min(10, len(fraud))):
    sample = fraud.iloc[i].values[1:-1]  # Exclude Time and Class
    print(f"Fraud #{i+1}: {sample[:5]}... (30 features)")
    print(f"Full sample: {sample.tolist()}")
    print("-"*50)