# Customer Churn Prediction — Week 4

This project builds an end-to-end Machine Learning solution to predict whether a customer is likely to churn. It covers EDA, feature engineering, model training, hyperparameter tuning, evaluation, Pipeline saving, inference, and selected feature engineering steps using PySpark.

## The Problem

- **Goal:** Predict whether a customer will churn
- **Type:** Binary Classification
- **Target:** `Churn` (`Yes` / `No`)

The main objective is to identify customers who are more likely to leave so the business can prioritize retention efforts.

## The Dataset

**IBM Telco Customer Churn** dataset from Kaggle.

The dataset contains customer information such as:

- Customer demographics
- Tenure
- Phone and internet services
- Security and support services
- Contract type
- Payment method
- Monthly charges
- Total charges

The dataset contains both numerical and categorical variables, making it suitable for applying different preprocessing and feature-engineering techniques.

## Repository Structure

    week4/
    │
    ├── README.md
    ├── requirements.txt
    ├── feature_engineering.py
    ├── comparison.md
    │
    ├── train_model.ipynb
    ├── predict_model.ipynb
    ├── spark_feature_engineering.ipynb
    │
    └── model/
        └── final_pipeline.joblib

## How to Run

1. Install the required dependencies:

   `pip install -r requirements.txt`

2. Run **`train_model.ipynb`** first. It performs EDA, feature engineering, model training, tuning, evaluation, and saves the final Pipeline.

3. Run **`predict_model.ipynb`** to load the saved Pipeline and generate predictions on raw customer data.

4. Run **`spark_feature_engineering.ipynb`** to see selected feature-engineering transformations implemented using PySpark.

## Notebook 1 — Train & Save

The main notebook contains the complete ML workflow:

- Data understanding and EDA
- Train / validation / test split
- Baseline model
- Feature engineering
- Random Forest
- XGBoost / gradient-boosted model
- Hyperparameter tuning
- Cross-validation
- Model comparison
- Final test evaluation
- Error analysis
- Required visualizations
- Final Pipeline creation and saving

The test set is kept separate and is used only for final evaluation after model selection and tuning.

## Notebook 2 — Load & Predict

`predict_model.ipynb` represents the inference stage.

It:

- Loads `final_pipeline.joblib`
- Accepts raw customer data
- Generates churn predictions
- Generates prediction probabilities
- Displays the predictions with the input customer information

The model is **not retrained**, and preprocessing is not manually recreated.

The complete preprocessing and model are loaded together as one Pipeline, making the prediction workflow more consistent and reproducible.

## Notebook 3 — Spark Feature Engineering

`spark_feature_engineering.ipynb` demonstrates how selected feature-engineering transformations from the main notebook can be implemented using PySpark.

It:

- Loads the dataset using Spark
- Creates derived features
- Shows the resulting schema
- Displays transformed data
- Compares the Pandas/scikit-learn approach with PySpark

Spark becomes useful when datasets become too large to process efficiently on a single machine.

## Feature Engineering Concepts

### One-Hot Encoding
Converts categorical values into separate 0/1 columns. Useful for categories without a natural order. The main limitation is that high-cardinality features can create many columns.

### Ordinal / Label Encoding
Represents categories using numbers. Useful when categories have a meaningful order. Using it for unordered categories can introduce a false sense of ranking.

### Target / Mean Encoding
Represents a category using target statistics such as its average churn rate. It can be useful for high-cardinality features, but must be handled carefully because it can introduce target leakage.

### Scaling / Standardization
Transforms numerical features to a comparable scale. It is important for models sensitive to feature magnitude, while tree-based models generally do not require it.

### Missing-Value Imputation
Replaces missing values using methods such as median, mean, or most-frequent values. The imputation strategy should be learned from training data to avoid leakage.

### Binning
Converts continuous values into meaningful ranges. It can help capture patterns across groups but may also remove useful numerical detail.

### Interaction Features
Combines multiple variables to capture relationships between them. Useful when the combined effect matters, but creating too many interactions can cause overfitting.

### Ratio Features
Creates a relative measure between numerical variables. Ratios can expose useful relationships, but zero or very small denominators need to be handled carefully.

### Date / Time Features
Extracts information such as month, year, day, or elapsed time from date-related data. These features can help capture temporal patterns.

### Target Leakage
Occurs when information that would not be available at prediction time enters the model. Leakage can make results look unrealistically strong, so the project keeps preprocessing and evaluation leakage-safe.

## Models & Tuning

Two tree-based ensemble approaches are explored:

- **Random Forest** — a bagging approach that combines multiple decision trees.
- **XGBoost** — a boosting approach where trees are built sequentially to improve previous errors.

Both models are evaluated using the same validation strategy and tuned using cross-validation.

The primary evaluation metric is **F1-score**, supported by Precision, Recall, ROC-AUC, PR-AUC, and the Confusion Matrix.

## Results

The baseline and tuned models were compared using the same validation methodology.

The final model achieved a **test F1-score of approximately 0.628** on the held-out test set.

The project also includes:

- Model performance comparison
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Feature Importance
- Error Analysis

Detailed model comparison and selection reasoning are available in `comparison.md`.

## Model Pipeline

The final trained Pipeline is saved as:

`model/final_pipeline.joblib`

The Pipeline contains:

**Feature Engineering + Preprocessing + Model**

This allows new raw customer records to be passed directly into the saved artifact without manually rebuilding the preprocessing steps.

## Key Learnings

- Feature engineering can significantly improve model performance.
- The evaluation metric should match the business problem.
- Tree-based models can capture nonlinear relationships without requiring scaling.
- Cross-validation provides a better basis for hyperparameter tuning.
- The test set should remain untouched until final evaluation.
- A single saved Pipeline makes inference simpler and more reproducible.
- Error analysis helps identify where the model is actually struggling.
- Feature-engineering logic can be translated into PySpark for larger-scale processing.

## Conclusion

This project demonstrates a complete Machine Learning workflow for customer churn prediction, from raw data and EDA to feature engineering, model training, tuning, evaluation, and deployment-ready Pipeline serialization.

The final Pipeline can be loaded independently to make predictions on new customer records, while the Spark notebook demonstrates how selected feature-engineering steps can be implemented in a distributed environment.

**Overall, the project focuses on building an ML solution that is reproducible, leakage-aware, and reusable for real-world inference.**

## Week 4 — Core ML II + Databricks

**Project:** Customer Churn Prediction  
**Problem Type:** Binary Classification  
**Focus:** Feature Engineering, Tree Ensembles, Model Tuning, Pipeline Serialization & PySpark
