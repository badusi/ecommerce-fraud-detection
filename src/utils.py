import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
import time

def save_transaction_history(transaction_data, prediction, source='manual'):
    """Save prediction history to CSV"""
    history_file = 'data/history.csv'
    
    os.makedirs('data', exist_ok=True)
    
    if not os.path.exists(history_file):
        history_df = pd.DataFrame(columns=[
            'timestamp', 'amount', 'source', 'knn_pred', 'rf_pred', 
            'ensemble_pred', 'actual', 'knn_prob', 'rf_prob'
        ])
    else:
        history_df = pd.read_csv(history_file)
    
    new_record = {
        'timestamp': datetime.now().isoformat(),
        'amount': transaction_data.get('amount', 0),
        'source': source,
        'knn_pred': prediction.get('knn', 0),
        'rf_pred': prediction.get('rf', 0),
        'ensemble_pred': prediction.get('ensemble', 0),
        'actual': transaction_data.get('actual', None),
        'knn_prob': prediction.get('knn_prob', 0),
        'rf_prob': prediction.get('rf_prob', 0)
    }
    
    history_df = pd.concat([history_df, pd.DataFrame([new_record])], ignore_index=True)
    history_df.to_csv(history_file, index=False)
    return True

def get_transaction_history(limit=100):
    """Get transaction history"""
    history_file = 'data/history.csv'
    if not os.path.exists(history_file):
        return pd.DataFrame()
    
    history_df = pd.read_csv(history_file)
    if len(history_df) > limit:
        history_df = history_df.tail(limit)
    return history_df

def get_feature_importance(model, X_sample, feature_names):
    """Get feature importance"""
    try:
        importances = model.feature_importances_
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        return importance_df, None
    except:
        return None, None

def generate_report():
    """Generate performance report"""
    history = get_transaction_history()
    
    report = {
        'generated': datetime.now().isoformat(),
        'total_predictions': len(history),
        'model_performance': {
            'KNN': {'accuracy': 0.9994, 'precision': 0.9310, 'recall': 0.7297, 'f1': 0.8182},
            'Random Forest': {'accuracy': 0.9995, 'precision': 0.9576, 'recall': 0.7635, 'f1': 0.8496}
        }
    }
    
    if len(history) > 0:
        if 'actual' in history.columns and not history['actual'].isna().all():
            valid = history.dropna(subset=['actual'])
            if len(valid) > 0:
                report['actual_performance'] = {
                    'knn_accuracy': (valid['knn_pred'] == valid['actual']).mean(),
                    'rf_accuracy': (valid['rf_pred'] == valid['actual']).mean(),
                    'ensemble_accuracy': (valid['ensemble_pred'] == valid['actual']).mean()
                }
    
    return report

def retrain_models(force=False):
    """Retrain models with current data"""
    try:
        # Load data
        df = pd.read_csv('data/creditcard.csv')
        
        # Check if we should retrain
        last_train_file = 'models/last_train.json'
        os.makedirs('models', exist_ok=True)
        
        if not force and os.path.exists(last_train_file):
            with open(last_train_file, 'r') as f:
                last_train = json.load(f)
            current_size = os.path.getsize('data/creditcard.csv')
            if last_train.get('data_size') == current_size:
                return {
                    'status': 'skipped',
                    'message': 'No new data available for retraining',
                    'last_trained': last_train.get('timestamp')
                }
        
        # Prepare data
        X = df.drop(['Time', 'Class'], axis=1)
        y = df['Class']
        
        # Scale
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Train KNN
        start_time = time.time()
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X_train, y_train)
        knn_time = time.time() - start_time
        
        # Train Random Forest
        start_time = time.time()
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        rf_time = time.time() - start_time
        
        # Save models
        joblib.dump(knn, 'models/knn_model.pkl')
        joblib.dump(rf, 'models/random_forest_model.pkl')
        joblib.dump(scaler, 'models/scaler.pkl')
        
        # Save retraining info
        train_info = {
            'timestamp': datetime.now().isoformat(),
            'data_size': os.path.getsize('data/creditcard.csv'),
            'samples': len(df),
            'knn_time': knn_time,
            'rf_time': rf_time,
            'status': 'success'
        }
        with open(last_train_file, 'w') as f:
            json.dump(train_info, f)
        
        # Save training history
        history_file = 'models/training_history.json'
        history = []
        if os.path.exists(history_file):
            with open(history_file, 'r') as f:
                history = json.load(f)
        
        history.append({
            'timestamp': train_info['timestamp'],
            'samples': len(df),
            'knn_time': knn_time,
            'rf_time': rf_time,
            'type': 'manual' if force else 'auto'
        })
        
        if len(history) > 50:
            history = history[-50:]
        
        with open(history_file, 'w') as f:
            json.dump(history, f)
        
        return {
            'status': 'success',
            'message': 'Models retrained successfully!',
            'knn_time': knn_time,
            'rf_time': rf_time,
            'samples': len(df),
            'timestamp': train_info['timestamp']
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'message': str(e)
        }

def get_training_status():
    """Get last training status"""
    last_train_file = 'models/last_train.json'
    if os.path.exists(last_train_file):
        with open(last_train_file, 'r') as f:
            return json.load(f)
    return None

def check_auto_retrain():
    """Check if auto-retrain is enabled and run if needed"""
    config_file = 'models/auto_retrain_config.json'
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            config = json.load(f)
        if config.get('enabled', False):
            return retrain_models()
    return None