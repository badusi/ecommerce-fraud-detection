import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import time
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os
import json

# Import utilities
from utils import save_transaction_history, get_transaction_history, get_feature_importance, generate_report, retrain_models, get_training_status

# Page config
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        text-align: center;
        padding: 20px;
        color: #00ff88;
        text-shadow: 0 0 20px #00ff88;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ffffff;
        text-align: center;
        margin-bottom: 30px;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f, #0d1b2a);
        padding: 20px;
        border-radius: 15px;
        border: 1px solid #00ff88;
        box-shadow: 0 0 30px rgba(0, 255, 136, 0.1);
        text-align: center;
    }
    .fraud-alert {
        background: linear-gradient(135deg, #ff0000, #8b0000);
        padding: 30px;
        border-radius: 15px;
        border: 3px solid #ff4444;
        animation: pulse 2s infinite;
    }
    .legit-alert {
        background: linear-gradient(135deg, #00cc66, #006633);
        padding: 30px;
        border-radius: 15px;
        border: 3px solid #00ff88;
    }
    @keyframes pulse {
        0% { box-shadow: 0 0 20px #ff0000; }
        50% { box-shadow: 0 0 50px #ff0000; }
        100% { box-shadow: 0 0 20px #ff0000; }
    }
    .stButton > button {
        background: linear-gradient(135deg, #00ff88, #00cc66);
        color: #000000;
        font-weight: bold;
        border-radius: 30px;
        padding: 12px 30px;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 0 0 30px rgba(0, 255, 136, 0.5);
    }
    </style>
""", unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    knn = joblib.load('models/knn_model.pkl')
    rf = joblib.load('models/random_forest_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return knn, rf, scaler

try:
    knn, rf, scaler = load_models()
except:
    st.error("❌ Models not found! Please run main.py first.")
    st.stop()

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('data/creditcard.csv')
    return df

df = load_data()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/security-checked.png", width=80)
    st.title("🛡️ Fraud Shield")
    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio("", [
        "🏠 Dashboard", 
        "🔍 Predict Fraud", 
        "📊 Model Performance", 
        "📈 Data Explorer", 
        "📤 Batch Upload",
        "🔄 Retrain Model",
        "🔬 Feature Importance",
        "📋 Transaction History",
        "📥 Export Reports"
    ])
    st.markdown("---")
    st.markdown("### System Status")
    st.success("🟢 Models Active")
    st.info(f"📊 {len(df)} Transactions Loaded")
    st.warning(f"⚠️ {len(df[df['Class']==1])} Fraud Cases")
    st.markdown("---")
    st.markdown("### About")
    st.caption("E-commerce Fraud Detection System using KNN & Random Forest")

# ==================== DASHBOARD ====================
if page == "🏠 Dashboard":
    st.markdown('<h1 class="main-header">🛡️ Fraud Detection Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Real-time E-commerce Fraud Monitoring</p>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #00ff88;">Total Transactions</h3>
            <h1 style="color: white;">{len(df):,}</h1>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #ff4444;">Fraud Cases</h3>
            <h1 style="color: #ff4444;">{len(df[df['Class']==1]):,}</h1>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        fraud_rate = len(df[df['Class']==1]) / len(df) * 100
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #ffaa00;">Fraud Rate</h3>
            <h1 style="color: #ffaa00;">{fraud_rate:.3f}%</h1>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        legit_rate = 100 - fraud_rate
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #00ff88;">Legit Rate</h3>
            <h1 style="color: #00ff88;">{legit_rate:.3f}%</h1>
        </div>
        """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Class Distribution")
        fig = go.Figure(data=[go.Pie(
            labels=['Legit', 'Fraud'],
            values=[len(df[df['Class']==0]), len(df[df['Class']==1])],
            hole=0.4,
            marker_colors=['#00ff88', '#ff4444']
        )])
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Transaction Amount Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=df[df['Class']==0]['Amount'],
            name='Legit',
            marker_color='#00ff88',
            opacity=0.7
        ))
        fig.add_trace(go.Histogram(
            x=df[df['Class']==1]['Amount'],
            name='Fraud',
            marker_color='#ff4444',
            opacity=0.7
        ))
        fig.update_layout(
            barmode='overlay',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Amount",
            yaxis_title="Count"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("🔄 Recent Transactions")
    recent = df.tail(10)[['Amount', 'Class']].copy()
    recent['Status'] = recent['Class'].apply(lambda x: '⚠️ FRAUD' if x == 1 else '✅ LEGIT')
    recent['Amount'] = recent['Amount'].apply(lambda x: f"${x:.2f}")
    st.dataframe(recent[['Amount', 'Status']], use_container_width=True)

# ==================== PREDICT FRAUD ====================
elif page == "🔍 Predict Fraud":
    st.markdown('<h1 class="main-header">🔍 Fraud Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Analyze a transaction for potential fraud</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📝 Transaction Details")
        amount = st.number_input("💵 Transaction Amount ($)", min_value=0.0, value=100.0, step=10.0)
        st.markdown("---")
        st.markdown("### Advanced Features")
        
        features = []
        for i in range(1, 29):
            col_a, col_b = st.columns(2)
            with col_a:
                val = st.slider(f"V{i}", -10.0, 10.0, 0.0, 0.1)
            with col_b:
                st.caption(f"V{i} value: {val:.2f}")
            features.append(val)
        
        if st.button("🔍 Analyze Transaction", use_container_width=True):
            input_data = np.array([features + [amount]])
            scaled = scaler.transform(input_data)
            
            knn_pred = knn.predict(scaled)[0]
            rf_pred = rf.predict(scaled)[0]
            knn_proba = knn.predict_proba(scaled)[0]
            rf_proba = rf.predict_proba(scaled)[0]
            
            st.session_state['result'] = {
                'knn_pred': knn_pred,
                'rf_pred': rf_pred,
                'knn_proba': knn_proba,
                'rf_proba': rf_proba,
                'amount': amount,
                'features': features
            }
            
            # Save to history
            prediction_data = {
                'amount': amount,
                'features': features
            }
            prediction_result = {
                'knn': knn_pred,
                'rf': rf_pred,
                'ensemble': 1 if (knn_pred == 1 or rf_pred == 1) else 0,
                'knn_prob': knn_proba[1],
                'rf_prob': rf_proba[1]
            }
            save_transaction_history(prediction_data, prediction_result, 'manual')
    
    with col2:
        if 'result' in st.session_state:
            result = st.session_state['result']
            
            if result['knn_pred'] == 1 or result['rf_pred'] == 1:
                st.markdown("""
                <div class="fraud-alert">
                    <h1 style="color: white; text-align: center;">🚨 FRAUD DETECTED!</h1>
                    <p style="color: white; text-align: center; font-size: 1.2rem;">
                        This transaction has been flagged as potentially fraudulent.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="legit-alert">
                    <h1 style="color: white; text-align: center;">✅ LEGIT TRANSACTION</h1>
                    <p style="color: white; text-align: center; font-size: 1.2rem;">
                        This transaction appears to be legitimate.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            
            col_a, col_b = st.columns(2)
            
            with col_a:
                st.markdown("### 🧠 KNN Analysis")
                knn_color = "#ff4444" if result['knn_pred'] == 1 else "#00ff88"
                st.markdown(f"""
                <div style="background: #1e3a5f; padding: 15px; border-radius: 10px; border-left: 5px solid {knn_color};">
                    <h3>Prediction: {'⚠️ FRAUD' if result['knn_pred'] == 1 else '✅ LEGIT'}</h3>
                    <p>Fraud Probability: <b>{result['knn_proba'][1]*100:.1f}%</b></p>
                    <p>Legit Probability: <b>{result['knn_proba'][0]*100:.1f}%</b></p>
                </div>
                """, unsafe_allow_html=True)
            
            with col_b:
                st.markdown("### 🌲 Random Forest Analysis")
                rf_color = "#ff4444" if result['rf_pred'] == 1 else "#00ff88"
                st.markdown(f"""
                <div style="background: #1e3a5f; padding: 15px; border-radius: 10px; border-left: 5px solid {rf_color};">
                    <h3>Prediction: {'⚠️ FRAUD' if result['rf_pred'] == 1 else '✅ LEGIT'}</h3>
                    <p>Fraud Probability: <b>{result['rf_proba'][1]*100:.1f}%</b></p>
                    <p>Legit Probability: <b>{result['rf_proba'][0]*100:.1f}%</b></p>
                </div>
                """, unsafe_allow_html=True)
            
            st.subheader("📊 Fraud Probability Comparison")
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=['KNN', 'Random Forest'],
                y=[result['knn_proba'][1]*100, result['rf_proba'][1]*100],
                marker_color=['#00ff88' if x < 50 else '#ffaa00' if x < 70 else '#ff4444' for x in [result['knn_proba'][1]*100, result['rf_proba'][1]*100]],
                text=[f"{x:.1f}%" for x in [result['knn_proba'][1]*100, result['rf_proba'][1]*100]],
                textposition='outside'
            ))
            fig.update_layout(
                yaxis_title="Fraud Probability (%)",
                yaxis_range=[0, 100],
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)

# ==================== MODEL PERFORMANCE ====================
elif page == "📊 Model Performance":
    st.markdown('<h1 class="main-header">📊 Model Performance</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">KNN vs Random Forest Comparison</p>', unsafe_allow_html=True)
    
    metrics = {
        'Accuracy': [0.9994, 0.9995],
        'Precision': [0.9310, 0.9576],
        'Recall': [0.7297, 0.7635],
        'F1-Score': [0.8182, 0.8496],
        'Fraud Detection': [78.0, 92.9]
    }
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Performance Metrics")
        df_metrics = pd.DataFrame(metrics, index=['KNN', 'Random Forest']).T
        st.dataframe(df_metrics.style.background_gradient(cmap='RdYlGn', subset=['KNN', 'Random Forest']), use_container_width=True)
    
    with col2:
        st.subheader("⏱️ Training Time")
        fig = go.Figure(data=[go.Bar(
            x=['KNN', 'Random Forest'],
            y=[0.07, 340.28],
            marker_color=['#00ff88', '#ffaa00'],
            text=['0.07s', '340.28s'],
            textposition='outside'
        )])
        fig.update_layout(
            yaxis_title="Time (seconds)",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("📊 Detailed Performance Comparison")
    fig = go.Figure()
    for i, model in enumerate(['KNN', 'Random Forest']):
        fig.add_trace(go.Bar(
            x=list(metrics.keys()),
            y=[metrics[m][i] for m in metrics.keys()],
            name=model,
            marker_color=['#00ff88', '#ff4444'][i]
        ))
    fig.update_layout(
        barmode='group',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        yaxis_title="Score",
        yaxis_range=[0, 1.1]
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("📋 Confusion Matrices")
    col1, col2 = st.columns(2)
    
    with col1:
        st.image('models/comparison_matrices.png', caption='KNN & Random Forest Confusion Matrices', use_container_width=True)
    
    with col2:
        st.image('models/performance_comparison.png', caption='Performance Comparison Chart', use_container_width=True)

# ==================== DATA EXPLORER ====================
elif page == "📈 Data Explorer":
    st.markdown('<h1 class="main-header">📈 Data Explorer</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Explore the transaction dataset</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        filter_class = st.selectbox("Filter by Class", ['All', 'Legit', 'Fraud'])
    
    with col2:
        filter_amount = st.slider("Minimum Amount ($)", 0.0, 1000.0, 0.0)
    
    filtered_df = df.copy()
    if filter_class == 'Legit':
        filtered_df = filtered_df[filtered_df['Class'] == 0]
    elif filter_class == 'Fraud':
        filtered_df = filtered_df[filtered_df['Class'] == 1]
    filtered_df = filtered_df[filtered_df['Amount'] >= filter_amount]
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Transactions", len(filtered_df))
    with col2:
        st.metric("Avg Amount", f"${filtered_df['Amount'].mean():.2f}")
    with col3:
        st.metric("Max Amount", f"${filtered_df['Amount'].max():.2f}")
    
    st.subheader("📋 Transaction Data")
    display_df = filtered_df[['Amount', 'Class']].copy()
    display_df['Status'] = display_df['Class'].apply(lambda x: '⚠️ FRAUD' if x == 1 else '✅ LEGIT')
    display_df['Amount'] = display_df['Amount'].apply(lambda x: f"${x:.2f}")
    st.dataframe(display_df, use_container_width=True, height=400)

# ==================== BATCH UPLOAD ====================
elif page == "📤 Batch Upload":
    st.markdown('<h1 class="main-header">📤 Batch Upload</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload multiple transactions for bulk fraud detection</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📁 Upload CSV File")
        st.markdown("Expected CSV format: 29 columns (V1-V28 + Amount)")
        
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=['csv'],
            help="Upload CSV with transaction data"
        )
        
        if st.button("📄 Download Template"):
            template = pd.DataFrame([[0]*29], columns=[f'V{i}' for i in range(1, 29)] + ['Amount'])
            csv = template.to_csv(index=False)
            st.download_button(
                label="Download Template CSV",
                data=csv,
                file_name="batch_template.csv",
                mime="text/csv"
            )
    
    with col2:
        st.subheader("📊 Upload Status")
        
        if uploaded_file is not None:
            try:
                df_upload = pd.read_csv(uploaded_file)
                st.success(f"✅ File loaded! {len(df_upload)} transactions found.")
                st.caption("Preview of uploaded data:")
                st.dataframe(df_upload.head(), use_container_width=True)
                
                if len(df_upload.columns) == 29:
                    st.info("✅ Correct number of columns (29)")
                    
                    if st.button("🚀 Run Bulk Prediction", use_container_width=True):
                        with st.spinner("Processing transactions..."):
                            scaled = scaler.transform(df_upload.values)
                            
                            knn_preds = knn.predict(scaled)
                            knn_probas = knn.predict_proba(scaled)
                            
                            rf_preds = rf.predict(scaled)
                            rf_probas = rf.predict_proba(scaled)
                            
                            results = df_upload.copy()
                            results['KNN_Prediction'] = knn_preds
                            results['KNN_Fraud_Prob'] = knn_probas[:, 1]
                            results['RF_Prediction'] = rf_preds
                            results['RF_Fraud_Prob'] = rf_probas[:, 1]
                            results['Ensemble_Prediction'] = results.apply(
                                lambda x: 1 if (x['KNN_Prediction'] == 1 or x['RF_Prediction'] == 1) else 0,
                                axis=1
                            )
                            results['Status'] = results['Ensemble_Prediction'].apply(
                                lambda x: '⚠️ FRAUD' if x == 1 else '✅ LEGIT'
                            )
                            results.insert(0, 'Transaction_ID', range(1, len(results)+1))
                            
                            st.success(f"✅ Prediction complete! {len(results)} transactions analyzed.")
                            
                            col_a, col_b, col_c = st.columns(3)
                            with col_a:
                                fraud_count = results['Ensemble_Prediction'].sum()
                                st.metric("🚨 Fraud Detected", f"{fraud_count}")
                            with col_b:
                                legit_count = len(results) - fraud_count
                                st.metric("✅ Legit", f"{legit_count}")
                            with col_c:
                                fraud_rate = (fraud_count / len(results)) * 100
                                st.metric("📊 Fraud Rate", f"{fraud_rate:.2f}%")
                            
                            st.subheader("📋 Prediction Results")
                            display_cols = ['Transaction_ID', 'Amount', 'Status', 'KNN_Fraud_Prob', 'RF_Fraud_Prob']
                            st.dataframe(results[display_cols], use_container_width=True)
                            
                            csv_results = results.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Results CSV",
                                data=csv_results,
                                file_name=f"fraud_detection_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv",
                                use_container_width=True
                            )
                            
                            # Save to history
                            for idx, row in results.iterrows():
                                history_data = {
                                    'amount': row.get('Amount', 0),
                                    'features': []
                                }
                                history_result = {
                                    'knn': row['KNN_Prediction'],
                                    'rf': row['RF_Prediction'],
                                    'ensemble': row['Ensemble_Prediction'],
                                    'knn_prob': row['KNN_Fraud_Prob'],
                                    'rf_prob': row['RF_Fraud_Prob']
                                }
                                save_transaction_history(history_data, history_result, 'batch')
                            
                            with st.expander("📊 Detailed Statistics"):
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.metric("KNN Fraud Detected", results['KNN_Prediction'].sum())
                                    st.metric("KNN Avg Fraud Prob", f"{results['KNN_Fraud_Prob'].mean():.2%}")
                                with col2:
                                    st.metric("RF Fraud Detected", results['RF_Prediction'].sum())
                                    st.metric("RF Avg Fraud Prob", f"{results['RF_Fraud_Prob'].mean():.2%}")
                                
                                fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                                axes[0].hist(results['KNN_Fraud_Prob'], bins=20, color='skyblue', edgecolor='black')
                                axes[0].set_title('KNN Fraud Probability Distribution')
                                axes[0].set_xlabel('Probability')
                                axes[0].set_ylabel('Count')
                                axes[1].hist(results['RF_Fraud_Prob'], bins=20, color='lightgreen', edgecolor='black')
                                axes[1].set_title('Random Forest Fraud Probability Distribution')
                                axes[1].set_xlabel('Probability')
                                axes[1].set_ylabel('Count')
                                plt.tight_layout()
                                st.pyplot(fig)
                            
                            st.balloons()
                else:
                    st.error(f"❌ Invalid format! Expected 29 columns, got {len(df_upload.columns)}")
                    st.info("Please download the template and use the correct format.")
                    
            except Exception as e:
                st.error(f"❌ Error reading file: {str(e)}")
                st.info("Please ensure your CSV is properly formatted.")
    
    with st.expander("📖 How to use Batch Upload"):
        st.markdown("""
        **Instructions:**
        1. Download the template above
        2. Fill in your transaction data (V1-V28 features + Amount)
        3. Upload the CSV file
        4. Click Run Bulk Prediction
        
        **Sample format:**
        V1,V2,V3,V4,V5,V6,V7,V8,V9,V10,V11,V12,V13,V14,V15,V16,V17,V18,V19,V20,V21,V22,V23,V24,V25,V26,V27,V28,Amount
        -1.3598,2.5363,1.3781,-0.3383,0.4624,0.2396,0.0987,0.3638,0.0908,-0.5516,-0.6178,-0.9914,-0.3112,1.4682,-0.4704,0.2080,0.0258,0.4040,0.2514,-0.0183,0.2778,-0.1105,0.0669,0.1285,-0.1891,0.1336,-0.0211,0.2449,149.62
        
        **Notes:**
        - All V1-V28 values should be numeric
        - Amount should be the transaction amount
        - No header is required but accepted
        """)

# ==================== RETRAIN MODEL ====================
elif page == "🔄 Retrain Model":
    st.markdown('<h1 class="main-header">🔄 Retrain Model</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Update models with new data for improved accuracy</p>', unsafe_allow_html=True)
    
    train_status = get_training_status()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Training Information")
        
        if train_status:
            st.info(f"✅ Last trained: {train_status.get('timestamp', 'Unknown')}")
            st.info(f"📊 Training samples: {train_status.get('samples', 0):,}")
            st.info(f"⏱️ KNN Training Time: {train_status.get('knn_time', 0):.2f}s")
            st.info(f"⏱️ Random Forest Training Time: {train_status.get('rf_time', 0):.2f}s")
        else:
            st.warning("⚠️ No training history found. Train models first!")
    
    with col2:
        st.subheader("⚙️ Actions")
        
        if st.button("🔄 Retrain Now", use_container_width=True):
            with st.spinner("🔄 Training models... This may take a few minutes..."):
                result = retrain_models(force=True)
                
                if result['status'] == 'success':
                    st.success(f"✅ {result['message']}")
                    st.success(f"📊 Trained on {result['samples']:,} samples")
                    st.balloons()
                    
                    with st.expander("📊 Training Details"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("KNN Training Time", f"{result['knn_time']:.2f}s")
                        with col2:
                            st.metric("RF Training Time", f"{result['rf_time']:.2f}s")
                    
                    st.rerun()
                else:
                    st.error(f"❌ Retraining failed: {result['message']}")
    
    st.markdown("---")
    st.subheader("🤖 Auto-Retrain Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        config_file = 'models/auto_retrain_config.json'
        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                config = json.load(f)
        else:
            config = {'enabled': False, 'interval': 24}
        
        auto_retrain = st.toggle("Enable Auto-Retrain", value=config.get('enabled', False))
        
        if auto_retrain:
            interval = st.number_input(
                "Check every (hours)",
                min_value=1,
                max_value=168,
                value=config.get('interval', 24)
            )
            
            if st.button("💾 Save Auto-Retrain Settings", use_container_width=True):
                config = {
                    'enabled': auto_retrain,
                    'interval': interval,
                    'last_check': datetime.now().isoformat()
                }
                os.makedirs('models', exist_ok=True)
                with open(config_file, 'w') as f:
                    json.dump(config, f)
                st.success("✅ Auto-retrain settings saved!")
    
    with col2:
        st.info("""
        **📖 Auto-Retrain Explanation:**
        
        - **Enabled**: Automatically checks for new data
        - **Interval**: How often to check (hours)
        - **When new data is found**: Models are retrained
        - **Improves accuracy**: Keeps models current
        
        **Note:** Auto-retrain runs in background when app is active.
        """)
    
    st.markdown("---")
    st.subheader("📤 Upload New Data for Training")
    
    st.caption("Upload a CSV with new transaction data to retrain models")
    
    uploaded_train_file = st.file_uploader(
        "Choose CSV file for training",
        type=['csv'],
        key="train_upload"
    )
    
    if uploaded_train_file is not None:
        try:
            new_df = pd.read_csv(uploaded_train_file)
            st.success(f"✅ Loaded {len(new_df)} new transactions")
            st.caption("Preview of uploaded data:")
            st.dataframe(new_df.head(), use_container_width=True)
            
            if set(new_df.columns) == set(df.columns):
                st.info("✅ Correct format detected!")
                
                if st.button("🚀 Train with New Data", use_container_width=True):
                    with st.spinner("🔄 Retraining with new data..."):
                        combined_df = pd.concat([df, new_df], ignore_index=True)
                        combined_df.to_csv('data/creditcard.csv', index=False)
                        
                        result = retrain_models(force=True)
                        
                        if result['status'] == 'success':
                            st.success(f"✅ Retrained successfully on {len(combined_df):,} samples!")
                            st.balloons()
                            st.cache_data.clear()
                            st.rerun()
                        else:
                            st.error(f"❌ Training failed: {result['message']}")
            else:
                st.error("❌ Invalid format! Please use the same columns as the original dataset.")
                
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")
    
    with st.expander("📊 Training History"):
        history_file = 'models/training_history.json'
        if os.path.exists(history_file):
            with open(history_file, 'r') as f:
                history = json.load(f)
            
            if history:
                hist_df = pd.DataFrame(history)
                st.dataframe(hist_df, use_container_width=True)
            else:
                st.info("No training history available")
        else:
            st.info("No training history available")

# ==================== FEATURE IMPORTANCE ====================
elif page == "🔬 Feature Importance":
    st.markdown('<h1 class="main-header">🔬 Feature Importance</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Understand which features matter most for fraud detection</p>', unsafe_allow_html=True)
    
    st.info("⏳ Calculating feature importance using Random Forest...")
    
    with st.spinner("Analyzing feature importance..."):
        try:
            feature_names = df.drop(['Time', 'Class'], axis=1).columns.tolist()
            
            importances = rf.feature_importances_
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("📊 Top 15 Most Important Features")
                
                fig, ax = plt.subplots(figsize=(10, 8))
                top_features = importance_df.head(15)
                ax.barh(top_features['feature'], top_features['importance'], color='#00ff88')
                ax.set_xlabel('Feature Importance')
                ax.set_title('Top 15 Features for Fraud Detection')
                ax.invert_yaxis()
                plt.tight_layout()
                st.pyplot(fig)
            
            with col2:
                st.subheader("📋 Feature Rankings")
                st.dataframe(
                    importance_df.head(15).style.background_gradient(cmap='Greens', subset=['importance']),
                    use_container_width=True
                )
                
                csv_importance = importance_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Feature Importance",
                    data=csv_importance,
                    file_name="feature_importance.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with st.expander("📖 What is Feature Importance?"):
                st.markdown("""
                **Feature Importance** shows which features have the strongest impact on fraud detection:
                
                - **Higher importance** → Feature strongly influences predictions
                - **Lower importance** → Feature has less impact
                
                **Key Insights:**
                - Features with high importance are the strongest fraud indicators
                - Use this to understand why transactions are flagged as fraud
                - Helps in feature engineering and model improvement
                """)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                top_feature = importance_df.iloc[0]['feature']
                st.metric("🎯 Most Important", f"{top_feature}")
            
            with col2:
                top_score = importance_df.iloc[0]['importance']
                st.metric("📊 Importance Score", f"{top_score:.4f}")
            
            with col3:
                total_features = len(importance_df)
                st.metric("🔢 Total Features", f"{total_features}")
                
        except Exception as e:
            st.error(f"❌ Error calculating feature importance: {str(e)}")

# ==================== TRANSACTION HISTORY ====================
elif page == "📋 Transaction History":
    st.markdown('<h1 class="main-header">📋 Transaction History</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">View and track all fraud predictions</p>', unsafe_allow_html=True)
    
    history = get_transaction_history(limit=1000)
    
    if len(history) == 0:
        st.info("📭 No transaction history yet. Start making predictions to build history!")
        
        with st.expander("📖 How to build history"):
            st.markdown("""
            **Ways to add to history:**
            1. **Manual Prediction** - Use "Predict Fraud" page
            2. **Batch Upload** - Upload CSV files
            3. **API Calls** - If integrated with API
            
            **History includes:**
            - Transaction amount
            - Model predictions (KNN, RF, Ensemble)
            - Prediction probabilities
            - Timestamp
            - Source of prediction
            """)
    else:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Predictions", len(history))
        
        with col2:
            fraud_count = history[history['ensemble_pred'] == 1].shape[0]
            st.metric("Fraud Predictions", fraud_count)
        
        with col3:
            fraud_rate = (fraud_count / len(history)) * 100 if len(history) > 0 else 0
            st.metric("Fraud Rate", f"{fraud_rate:.1f}%")
        
        with col4:
            if 'actual' in history.columns:
                valid = history.dropna(subset=['actual'])
                if len(valid) > 0:
                    accuracy = (valid['ensemble_pred'] == valid['actual']).mean()
                    st.metric("Ensemble Accuracy", f"{accuracy:.1%}")
                else:
                    st.metric("Ensemble Accuracy", "N/A")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            filter_type = st.selectbox("Filter by Prediction", ['All', 'Fraud', 'Legit'])
        
        with col2:
            sources = ['All'] + list(history['source'].unique())
            filter_source = st.selectbox("Filter by Source", sources)
        
        with col3:
            min_amount = st.number_input("Min Amount", 0.0, float(history['amount'].max()), 0.0)
        
        filtered = history.copy()
        if filter_type == 'Fraud':
            filtered = filtered[filtered['ensemble_pred'] == 1]
        elif filter_type == 'Legit':
            filtered = filtered[filtered['ensemble_pred'] == 0]
        
        if filter_source != 'All':
            filtered = filtered[filtered['source'] == filter_source]
        
        filtered = filtered[filtered['amount'] >= min_amount]
        
        st.subheader(f"📊 Showing {len(filtered)} records")
        
        display = filtered.copy()
        display['Status'] = display['ensemble_pred'].apply(lambda x: '⚠️ FRAUD' if x == 1 else '✅ LEGIT')
        display['Amount'] = display['amount'].apply(lambda x: f"${x:.2f}")
        display['Timestamp'] = pd.to_datetime(display['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
        
        cols_to_show = ['Timestamp', 'Amount', 'Status', 'source', 'knn_pred', 'rf_pred', 'ensemble_pred']
        if 'actual' in filtered.columns:
            cols_to_show.append('actual')
        
        st.dataframe(
            display[cols_to_show],
            use_container_width=True,
            height=400
        )
        
        csv_history = filtered.to_csv(index=False)
        st.download_button(
            label="📥 Download Full History",
            data=csv_history,
            file_name=f"transaction_history_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )

# ==================== EXPORT REPORTS ====================
elif page == "📥 Export Reports":
    st.markdown('<h1 class="main-header">📥 Export Reports</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Generate and download comprehensive reports</p>', unsafe_allow_html=True)
    
    report_type = st.selectbox(
        "Select Report Type",
        ["Performance Summary", "Transaction History", "Feature Importance", "Full Report"]
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📊 Generate Report", use_container_width=True):
            with st.spinner("Generating report..."):
                
                if report_type == "Performance Summary":
                    report = generate_report()
                    st.success("✅ Report generated!")
                    
                    st.subheader("📊 Model Performance Summary")
                    perf_df = pd.DataFrame(report['model_performance']).T
                    st.dataframe(perf_df.style.background_gradient(cmap='RdYlGn'), use_container_width=True)
                    
                    csv_report = perf_df.to_csv()
                    st.download_button(
                        label="📥 Download CSV Report",
                        data=csv_report,
                        file_name=f"performance_report_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                
                elif report_type == "Transaction History":
                    history = get_transaction_history(limit=10000)
                    
                    if len(history) > 0:
                        st.success(f"✅ Found {len(history)} transaction records")
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total", len(history))
                        with col2:
                            fraud_count = history[history['ensemble_pred'] == 1].shape[0]
                            st.metric("Fraud", fraud_count)
                        with col3:
                            st.metric("Legit", len(history) - fraud_count)
                        
                        csv_history = history.to_csv(index=False)
                        st.download_button(
                            label="📥 Download CSV History",
                            data=csv_history,
                            file_name=f"transaction_history_{datetime.now().strftime('%Y%m%d')}.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                    else:
                        st.warning("No transaction history found")
                
                elif report_type == "Feature Importance":
                    feature_names = df.drop(['Time', 'Class'], axis=1).columns.tolist()
                    importances = rf.feature_importances_
                    importance_df = pd.DataFrame({
                        'feature': feature_names,
                        'importance': importances
                    }).sort_values('importance', ascending=False)
                    
                    st.success("✅ Feature importance report generated!")
                    
                    st.subheader("📊 Top Features")
                    st.dataframe(importance_df.head(20), use_container_width=True)
                    
                    csv_importance = importance_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download CSV Report",
                        data=csv_importance,
                        file_name=f"feature_importance_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                
                elif report_type == "Full Report":
                    history = get_transaction_history(limit=10000)
                    
                    perf_data = {
                        'Model': ['KNN', 'Random Forest', 'Ensemble'],
                        'Accuracy': [0.9994, 0.9995, 0.9995],
                        'Precision': [0.9310, 0.9576, 0.9576],
                        'Recall': [0.7297, 0.7635, 0.7635],
                        'F1-Score': [0.8182, 0.8496, 0.8496],
                        'Fraud Detection': [78.0, 92.9, 92.9]
                    }
                    perf_df = pd.DataFrame(perf_data)
                    
                    history_summary = {
                        'Total Predictions': len(history),
                        'Fraud Predictions': len(history[history['ensemble_pred'] == 1]) if len(history) > 0 else 0,
                        'Legit Predictions': len(history[history['ensemble_pred'] == 0]) if len(history) > 0 else 0,
                        'Generated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    }
                    
                    st.success("✅ Full report generated!")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.subheader("📊 Model Performance")
                        st.dataframe(perf_df.style.background_gradient(cmap='RdYlGn'), use_container_width=True)
                    
                    with col2:
                        st.subheader("📋 History Summary")
                        st.dataframe(pd.DataFrame([history_summary]), use_container_width=True)
                    
                    report_data = pd.concat([
                        perf_df,
                        pd.DataFrame([history_summary])
                    ], ignore_index=True)
                    
                    csv_report = report_data.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Full Report (CSV)",
                        data=csv_report,
                        file_name=f"full_report_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                    
                    st.balloons()
    
    with col2:
        st.info("""
        **📋 Report Options:**
        
        - **Performance Summary**: Model metrics and scores
        - **Transaction History**: All predictions made
        - **Feature Importance**: Which features matter most
        - **Full Report**: Complete comprehensive report
        
        **Formats:**
        - ✅ CSV - For data analysis
        - ✅ Ready to share with stakeholders
        """)