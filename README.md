# Predict Customer Churn

Project **Predict Customer Churn** of the **ML DevOps Engineer Nanodegree (Udacity)**.

The goal of this repository is to build a reproducible and testable ML pipeline that predicts whether a bank customer will churn and logs the full workflow (data import, EDA, feature engineering, model training and evaluation).

---

## Project Description

This project uses historical bank customer data to predict **customer attrition (churn)**.  

The code base is structured as a small ML “library”:

- Functions are implemented in `churn_library.py`.
- Each function is tested and logged using `churn_script_logging_and_tests.py`.
- Outputs (plots, models, and logs) are written to dedicated folders so that the pipeline is reproducible and easy to debug.

Main steps of the pipeline:

1. **Import data** from `bank_data.csv`.
2. **Perform EDA** and save plots (churn distribution, age distribution, correlation heatmap, etc.).
3. **Encode categorical variables** using target encoding.
4. **Engineer features** and create train/test splits.
5. **Train models**:
   - Random Forest (with GridSearchCV hyperparameter tuning)
   - Logistic Regression (baseline)
6. **Evaluate models** and save:
   - Classification reports (train & test)
   - ROC curves
   - Feature importance plot
7. **Log every step and test** to `./logs/churn_library.log`.

---

## Files and Data Description

Top-level structure (key files only):

```text
project-1-predict-customer-churn/
│
├── data/
│   └── bank_data.csv               # Source dataset
│
├── images/
│   ├── eda/                        # EDA plots
│   │   ├── churn_distribution.png
│   │   ├── customer_age_distribution.png
│   │   ├── marital_status_distribution.png
│   │   ├── total_trans_Ct.png
│   │   └── heatmap.png
│   └── results/                    # Model evaluation plots
│       ├── rf_results.png
│       ├── logistic_results.png
│       ├── feature_importance.png
│       └── ROC_Curve.png
│
├── logs/
│   └── churn_library.log           # Logs from test script
│
├── models/
│   ├── rfc_model.pkl               # Trained Random Forest
│   └── logistic_model.pkl          # Trained Logistic Regression
│
├── churn_library.py                # Main ML pipeline (library functions)
├── churn_script_logging_and_tests.py  # Tests + logging
├── churn_notebook.ipynb            # Exploration / development notebook
├── requirements_py3.6.txt          # Dependency list (Udacity starter)
└── README.md

## Running Files

3.1. Environment Setup

Create and activate your environment (example with conda):

conda create -n churn-env python=3.8 -y
conda activate churn-env
pip install -r requirements_py3.6.txt   # or an adapted requirements file

3.2. Running the main pipeline

To run the end-to-end churn pipeline (data import → EDA → feature engineering → model training → result plots):

python churn_library.py

Expected results:

EDA figures written to ./images/eda/

Model evaluation figures written to ./images/results/

Trained models written to ./models/

4. Testing and Logging
4.1. Running the tests

All tests and logging are handled by:

python churn_script_logging_and_tests.py

This script:

Imports functions from churn_library.py.

Runs the following test functions:

test_import(import_data)

test_eda(perform_eda)

test_encoder_helper(encoder_helper)

test_perform_feature_engineering(perform_feature_engineering)

test_train_models(train_models)

Raises an exception if any test fails.