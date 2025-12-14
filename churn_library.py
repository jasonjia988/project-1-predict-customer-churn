# library doc string
'''
This is a Python module, which:
    - imports df
    - performs EDA
    - performs feature engineering
    - generates and saves plots
    - trains models

Author: Yanzhao Jia
Date: 09 December 2025
'''

# import libraries
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import plot_roc_curve, classification_report
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme()
os.environ['QT_QPA_PLATFORM'] = 'offscreen'


def import_data(pth):
    '''
    returns dataframe for the csv found at pth

    input:
            pth: a path to the csv
    output:
            df: pandas dataframe
    '''
    data_frame = pd.read_csv(f'{pth}')
    return data_frame


def perform_eda(df: pd.DataFrame) -> None:
    """
    Perform EDA on df and save figures to the images/eda folder.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe containing the raw customer churn data.

    Returns
    -------
    None
    """
    # Ensure output directory exists
    output_dir = "./images/eda"
    os.makedirs(output_dir, exist_ok=True)

    # Create churn flag: 0 = Existing Customer, 1 = others
    df["Churn"] = df["Attrition_Flag"].apply(
        lambda val: 0 if val == "Existing Customer" else 1
    )

    # 1. Churn histogram
    fig, ax = plt.subplots(figsize=(20, 10))
    df["Churn"].hist(ax=ax)
    ax.set_title("Churn Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "churn_distribution.png"))
    plt.close(fig)

    # 2. Customer_Age histogram
    fig, ax = plt.subplots(figsize=(20, 10))
    df["Customer_Age"].hist(ax=ax)
    ax.set_title("Customer Age Distribution")
    ax.set_xlabel("Customer Age")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "customer_age_distribution.png"))
    plt.close(fig)

    # 3. Marital_Status distribution (normalized bar chart)
    fig, ax = plt.subplots(figsize=(20, 10))
    df["Marital_Status"].value_counts(normalize=True).plot(kind="bar", ax=ax)
    ax.set_title("Marital Status Distribution (Normalized)")
    ax.set_xlabel("Marital Status")
    ax.set_ylabel("Proportion")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "marital_status_distribution.png"))
    plt.close(fig)

    # 4. Total_Trans_Ct histogram with KDE
    fig, ax = plt.subplots(figsize=(20, 10))
    sns.histplot(df["Total_Trans_Ct"], stat="density", kde=True, ax=ax)
    ax.set_title("Total Transaction Count Distribution")
    ax.set_xlabel("Total_Trans_Ct")
    ax.set_ylabel("Density")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "total_trans_Ct.png"))
    plt.close(fig)

    # 5. Feature correlation heatmap (numeric columns only)
    numeric_df = df.select_dtypes(include="number")
    corr_matrix = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(20, 10))
    sns.heatmap(
        corr_matrix,
        annot=False,
        cmap="Dark2_r",
        linewidths=2,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Numeric Features)")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "heatmap.png"))
    plt.close(fig)


def encoder_helper(df, category_lst, response):
    """
    Adds target-encoded columns for each categorical column.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe
    category_lst : list
        List of categorical column names to encode
    response : str
        The target column used to compute mean values (e.g., 'Churn')

    Returns
    -------
    df : pandas.DataFrame
        Dataframe with new encoded columns appended
    """
    # Ensure the response column exists
    if response not in df.columns:
        df['Churn'] = df['Attrition_Flag'].apply(
            lambda val: 0 if val == "Existing Customer" else 1
        )
        response = 'Churn'

    for col in category_lst:
        # Compute mean response per category
        mean_per_category = df.groupby(col)[response].mean()

        # Map the mean values back to the dataframe
        df[f"{col}_Churn"] = df[col].map(mean_per_category)

    return df


def perform_feature_engineering(df, response):
    '''
    input:
              df: pandas dataframe
              response: string of response name [optional argument that could be used for naming variables or index y column]

    output:
              X_train: X training data
              X_test: X testing data
              y_train: y training data
              y_test: y testing data
    '''
    keep_cols = [
        'Customer_Age',
        'Dependent_count',
        'Months_on_book',
        'Total_Relationship_Count',
        'Months_Inactive_12_mon',
        'Contacts_Count_12_mon',
        'Credit_Limit',
        'Total_Revolving_Bal',
        'Avg_Open_To_Buy',
        'Total_Amt_Chng_Q4_Q1',
        'Total_Trans_Amt',
        'Total_Trans_Ct',
        'Total_Ct_Chng_Q4_Q1',
        'Avg_Utilization_Ratio',
        'Gender_Churn',
        'Education_Level_Churn',
        'Marital_Status_Churn',
        'Income_Category_Churn',
        'Card_Category_Churn']
    X = df[keep_cols].copy()
    y = df[response].copy()

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    return x_train, x_test, y_train, y_test


def classification_report_image(y_train,
                                y_test,
                                y_train_preds_lr,
                                y_train_preds_rf,
                                y_test_preds_lr,
                                y_test_preds_rf):
    '''
    produces classification report for training and testing results and stores report as image
    in images folder
    input:
            y_train: training response values
            y_test:  test response values
            y_train_preds_lr: training predictions from logistic regression
            y_train_preds_rf: training predictions from random forest
            y_test_preds_lr: test predictions from logistic regression
            y_test_preds_rf: test predictions from random forest

    output:
             None
    '''
    # Make sure output directory exists
    results_dir = "./images/results"
    os.makedirs(results_dir, exist_ok=True)

    # ---------- Random Forest ----------
    plt.figure(figsize=(8, 8))

    # Title
    plt.text(
        0.01,
        1.25,
        "Random Forest Train",
        {"fontsize": 10},
        fontproperties="monospace",
    )

    # Train report (corrected: y_train vs y_train_preds_rf)
    plt.text(
        0.01,
        0.95,
        classification_report(y_train, y_train_preds_rf),
        {"fontsize": 10},
        fontproperties="monospace",
    )

    # Test title
    plt.text(
        0.01,
        0.55,
        "Random Forest Test",
        {"fontsize": 10},
        fontproperties="monospace",
    )

    # Test report (corrected: y_test vs y_test_preds_rf)
    plt.text(
        0.01,
        0.25,
        classification_report(y_test, y_test_preds_rf),
        {"fontsize": 10},
        fontproperties="monospace",
    )

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "rf_results.png"))
    plt.close()

    # ---------- Logistic Regression ----------
    plt.figure(figsize=(8, 8))

    # Title
    plt.text(
        0.01,
        1.25,
        "Logistic Regression Train",
        {"fontsize": 10},
        fontproperties="monospace",
    )

    # Train report
    plt.text(
        0.01,
        0.95,
        classification_report(y_train, y_train_preds_lr),
        {"fontsize": 10},
        fontproperties="monospace",
    )

    # Test title
    plt.text(
        0.01,
        0.55,
        "Logistic Regression Test",
        {"fontsize": 10},
        fontproperties="monospace",
    )

    # Test report
    plt.text(
        0.01,
        0.25,
        classification_report(y_test, y_test_preds_lr),
        {"fontsize": 10},
        fontproperties="monospace",
    )

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "logistic_results.png"))
    plt.close()


def feature_importance_plot(model, X_data, output_pth):
    '''
    creates and stores the feature importances in pth
    input:
            model: model object containing feature_importances_
            X_data: pandas dataframe of X values
            output_pth: path to store the figure

    output:
             None
    '''
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    names = [X_data.columns[i] for i in indices]

    plt.figure(figsize=(10, 6))
    plt.title("Feature Importance")
    plt.bar(range(X_data.shape[1]), importances[indices])
    plt.xticks(range(X_data.shape[1]), names, rotation=90)
    plt.tight_layout()
    plt.savefig(output_pth)
    plt.close()


def train_models(X_train, X_test, y_train, y_test):
    '''
    train, store model results: images + scores, and store models
    input:
              X_train: X training data
              X_test: X testing data
              y_train: y training data
              y_test: y testing data
    output:
              None
    '''
 # Ensure output directories exist
    os.makedirs("images/results", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # ---------------------------
    # 1. Train Logistic Regression
    # ---------------------------
    lrc = LogisticRegression(solver="lbfgs", max_iter=3000)
    lrc.fit(X_train, y_train)

    y_train_preds_lr = lrc.predict(X_train)
    y_test_preds_lr = lrc.predict(X_test)

    # ---------------------------
    # 2. Train Random Forest (GridSearchCV)
    # ---------------------------
    param_grid = {
        "n_estimators": [200, 500],
        "max_features": ["auto", "sqrt"],
        "max_depth": [4, 5, 100],
        "criterion": ["gini", "entropy"],
    }

    rfc = RandomForestClassifier(random_state=42)
    cv_rfc = GridSearchCV(rfc, param_grid, cv=5)
    cv_rfc.fit(X_train, y_train)

    best_rf = cv_rfc.best_estimator_
    y_train_preds_rf = best_rf.predict(X_train)
    y_test_preds_rf = best_rf.predict(X_test)

    # ---------------------------
    # 3. Save classification reports
    # ---------------------------
    classification_report_image(
        y_train,
        y_test,
        y_train_preds_lr,
        y_train_preds_rf,
        y_test_preds_lr,
        y_test_preds_rf
    )

    # ---------------------------
    # 4. Save feature importance plot
    # ---------------------------
    feature_importance_plot(
        best_rf,
        X_train,
        "images/results/feature_importance.png",
    )

    # ---------------------------
    # 5. Save trained models
    # ---------------------------
    joblib.dump(best_rf, "models/rfc_model.pkl")
    joblib.dump(lrc, "models/logistic_model.pkl")

    # ---------------------------
    # 6. ROC Curve comparison
    # ---------------------------
    plt.figure(figsize=(12, 8))
    ax = plt.gca()

    # Plot LR ROC
    lr_disp = plot_roc_curve(lrc, X_test, y_test, ax=ax, alpha=0.8)

    # Plot RF ROC
    rf_disp = plot_roc_curve(best_rf, X_test, y_test, ax=ax, alpha=0.8)

    plt.tight_layout()
    plt.savefig("images/results/ROC_Curve.png")
    plt.close()

    if __name__ == '__main__':
        # read data
        DATA = import_data("./data/bank_data.csv")

        # perform EDA and store plots in images
        perform_eda(DATA)

        # process feature engineering
        X_TRAIN, X_TEST, Y_TRAIN, Y_TEST = perform_feature_engineering(
            DATA, 'Churn')

        # train models
        train_models(X_TRAIN, X_TEST, Y_TRAIN, Y_TEST)
