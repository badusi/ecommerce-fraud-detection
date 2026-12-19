import joblib
import numpy as np

# Load models
knn = joblib.load('models/knn_model.pkl')
rf = joblib.load('models/random_forest_model.pkl')
scaler = joblib.load('models/scaler.pkl')

# ====== FRAUD CASE (29 features: V1-V28 + Amount) ======
fraud_sample = np.array([[
    -2.312226542, 1.951992011, -1.609850732, 3.997905588, -0.522187865,
    -1.426545319, -2.537387306, 1.391657248, -2.770089277, -2.772272145,
    3.202033207, -2.899907388, -0.595221881, -4.289253782, 0.38972412,
    -1.14074718, -2.830055675, -0.016822468, 0.416955705, 0.126910559,
    0.517232371, -0.035049369, -0.465211076, 0.320198199, 0.044519167,
    0.177839798, 0.261145003, -0.143275875, 0.0  # 29 features (V1-V28 + Amount)
]])

# ====== LEGIT CASE (29 features: V1-V28 + Amount) ======
legit_sample = np.array([[
    -1.359807134, -0.072781173, 2.536346738, 1.378155224, -0.33832077,
    0.462387778, 0.239598554, 0.098697901, 0.36378697, 0.090794172,
    -0.551599533, -0.617800856, -0.991389847, -0.311169354, 1.468176972,
    -0.470400525, 0.207971242, 0.02579058, 0.40399296, 0.251412098,
    -0.018306778, 0.277837576, -0.11047391, 0.066928075, 0.128539358,
    -0.189114844, 0.133558377, -0.021053053, 149.62  # 29 features (V1-V28 + Amount)
]])

def predict_transaction(sample, label):
    print(f"\n{'='*50}")
    print(f"TESTING: {label}")
    print('='*50)
    
    # Scale
    scaled = scaler.transform(sample)
    
    # Predict
    knn_pred = knn.predict(scaled)[0]
    rf_pred = rf.predict(scaled)[0]
    knn_proba = knn.predict_proba(scaled)[0]
    rf_proba = rf.predict_proba(scaled)[0]
    
    print(f"\nKNN: {'⚠️ FRAUD' if knn_pred == 1 else '✅ LEGIT'}")
    print(f"  - Fraud probability: {knn_proba[1]:.2%}")
    print(f"  - Legit probability: {knn_proba[0]:.2%}")
    
    print(f"\nRandom Forest: {'⚠️ FRAUD' if rf_pred == 1 else '✅ LEGIT'}")
    print(f"  - Fraud probability: {rf_proba[1]:.2%}")
    print(f"  - Legit probability: {rf_proba[0]:.2%}")
    
    # Final verdict
    if knn_pred == 1 or rf_pred == 1:
        print(f"\n🚨 FINAL: FRAUD DETECTED!")
    else:
        print(f"\n✅ FINAL: LEGIT TRANSACTION")

# Test both
predict_transaction(fraud_sample, "FRAUD CASE")
predict_transaction(legit_sample, "LEGIT CASE")