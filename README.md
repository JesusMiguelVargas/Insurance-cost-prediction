# Insurance Cost Prediction Project 🏥💸

A Machine Learning project designed to predict medical insurance premiums (`charges`) based on demographic and health characteristics. This project compares multiple supervised learning algorithms and implements unsupervised clustering to identify risk profiles.

**📄 [Click here to read the full Technical Report (PDF)](docs/report.pdf)**

## 📂 Repository Structure

- **`data/`**: (Optional) Folder for raw datasets (e.g., `insurance.csv`).
- **`docs/`**: Project documentation and formal reports ([report.pdf](docs/report.pdf)).
- **`processed/`**: Directory for saving trained models and processed artifacts.
- **`dataset.py`**: Handles loading of the dataset from CSV files.
- **`preprocess.py`**: Performs data cleaning, duplicate removal, and categorical encoding (Label & One-Hot).
- **`models.py`**: Defines the machine learning models (XGBoost, Linear Regression).
- **`train.py`**: Main script for training, evaluating models, and printing metrics.
- **`predict.py`**: Script for performing inference on new data samples.
- **`requirements.txt`**: List of Python dependencies.

## 🛠️ Requirements

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
```

## ⚙️ Preprocessing

The data pipeline handles the following steps:
1.  **Cleaning**: Removal of duplicate records to ensure data quality.
2.  **Encoding**:
    -   **Label Encoding**: Applied to binary variables `sex` and `smoker`.
    -   **One-Hot Encoding**: Applied to the nominal variable `region` (northeast, northwest, southeast, southwest).
3.  **Splitting**: Data is divided into Training (80%) and Testing (20%) sets.

## 🚀 Execution

### 1. Training
To train the models and evaluate their performance:

```bash
python train.py
```

**Training Details**:
-   **Best Model**: **XGBoost Regressor** 🏆
-   **Hyperparameters**: `n_estimators=150`, `learning_rate=0.1`, `max_depth=3`.
-   **Objective**: minimizes Squared Error.
-   **Comparison**: Also evaluates a simple Linear Regression baseline.

### 2. Prediction
To generate a prediction for a sample user:

```bash
python predict.py
```

## 📊 Results & Benchmarks

The project evaluated three supervised approaches. **XGBoost** demonstrated superior performance by effectively capturing non-linear relationships (e.g., high costs for smokers).

| Model | R² Score | MAE (USD) | RMSE (USD) |
|-------|----------|-----------|------------|
| **XGBoost** | **0.9054** | **$2,209** | **$3,803** |
| Linear Regression | 0.8002 | $4,013 | $5,527 |
| Neural Network (ANN) | ~0.80 | ~4,000 | ~5,500 |

### Key Findings 💡
-   **Smoking Impact**: Being a smoker is the most critical factor, increasing insurance costs by approximately **$20,000 - $24,000 USD**.
-   **Age & BMI**: Secondary factors that significantly influence the premium.
-   **Clustering**: Unsupervised learning (K-Means + PCA) identified 3 distinct customer segments:
    1.  **Middle-aged families** (Medium risk).
    2.  **Older adults** (High risk, few children).
    3.  **Young adults** (Low risk).

## 📝 Technical Notes

-   **XGBoost Decision**: Chosen over Linear Regression and ANNs because it offers the best balance between accuracy and interpretability (Feature Importance, SHAP values).
-   **Unsupervised Learning**: K-Means with k=3 was selected after analyzing Silhouette scores and PCA visualization.
-   **Reproducibility**: `random_state=42` is used across splitters and models to ensure consistent results.

---
*Developed for the Data Analytics Course.*
