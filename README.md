# E-Commerce Fraud Detection

An interactive machine-learning application for detecting fraudulent card transactions. It compares K-Nearest Neighbors (KNN) and Random Forest models, supports single and batch predictions, and includes a Streamlit dashboard for exploring model performance and transaction data.

## Features

- Predict fraud for a single transaction or a CSV batch
- Compare KNN and Random Forest probability scores
- Explore transaction data, model metrics, and feature importance
- Retrain models and track transaction history
- Export prediction reports
- Interactive dashboard built with Streamlit and Plotly

## Model Approach

The project uses:

- **KNN** for distance-based classification
- **Random Forest** for ensemble-based classification
- **StandardScaler** for feature scaling
- **SMOTE** to address severe class imbalance during training
- **GridSearchCV** and stratified cross-validation for model selection

The original Kaggle credit-card dataset contains 284,807 transactions and 29 numerical features (28 PCA components plus `Amount`). The target column is `Class`, where `0` is legitimate and `1` is fraudulent.

> Fraud data is highly imbalanced, so accuracy alone is not sufficient. Precision, recall, F1-score, and recall for the fraud class are the most relevant evaluation metrics.

## Performance

The following metrics are from the included trained models. Results may vary when retraining with different data or package versions.

| Metric | KNN | Random Forest |
|---|---:|---:|
| Accuracy | 99.94% | 99.95% |
| Precision | 93.10% | 95.76% |
| Recall | 72.97% | 76.35% |
| F1-score | 81.82% | 84.96% |

Training outputs and comparison charts are available in `models/`.

![Model comparison](models/performance_comparison.png)

## Project Structure

```text
ecommerce-fraud-detection/
|-- data/
|   `-- creditcard.csv
|-- models/
|   |-- knn_model.pkl
|   |-- random_forest_model.pkl
|   |-- scaler.pkl
|   |-- performance_comparison.png
|   `-- comparison_matrices.png
|-- src/
|   |-- app.py                 # Streamlit application
|   |-- main.py                # Training and evaluation pipeline
|   |-- predict.py             # Command-line prediction examples
|   |-- auto_train.py          # Automated retraining logic
|   |-- test_all_fraud.py      # Batch testing utility
|   `-- utils.py               # Shared application utilities
|-- requirements.txt
`-- README.md
```

## Requirements

- Python 3.9 or newer
- Windows, Linux, or macOS
- The `creditcard.csv` dataset
- Enough memory for training and grid search

## Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/badusi/ecommerce-fraud-detection.git
cd ecommerce-fraud-detection
```

Create and activate a virtual environment:

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Dataset Setup

Place the dataset at:

```text
data/creditcard.csv
```

The project may already include the dataset. To download it manually, use the verified Kaggle dataset source or download `creditcard.csv` from Kaggle and place it in the `data/` folder.

Do not rename or restructure the required columns. The training and prediction code expects `V1` through `V28`, `Amount`, and `Class`.

## Train the Models

From the project root, run:

```bash
python src/main.py
```

This pipeline:

1. Loads and validates the dataset
2. Applies feature scaling
3. Creates a 70/30 stratified train-test split
4. Applies SMOTE to the training set
5. Tunes KNN and Random Forest hyperparameters
6. Evaluates both models
7. Saves trained artifacts to `models/`

Model training, especially Random Forest grid search, may take several minutes depending on the available CPU.

## Run the Application

```bash
streamlit run src/app.py
```

Open the local URL shown in the terminal, usually `http://localhost:8501`.

To test the saved models without the dashboard:

```bash
python src/predict.py
```

## Usage

### Single prediction

Enter values for `V1` through `V28` and `Amount` in the dashboard. The application scales the input and compares predictions from both models.

### Batch prediction

Upload a CSV containing the required feature columns. The dashboard processes the records and provides prediction results that can be reviewed or exported.

### Retraining

Use the retraining page or run the training pipeline again:

```bash
python src/main.py
```

## Limitations

- This project is for research and educational use.
- It is not a production-ready fraud prevention service.
- The dataset represents historical transactions and may not reflect newer fraud patterns.
- SMOTE can improve training balance but may also create synthetic patterns that do not exist in production.
- Predictions should be combined with additional risk signals and human review before taking financial action.

## Contributing

Contributions are welcome. Please open an issue to discuss major changes before submitting a pull request.

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run the application and verify the workflow
5. Submit a pull request

## License

No license has been added yet. Add an appropriate license before others reuse or distribute this project.
