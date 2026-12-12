# Random Forest
# Libraries: pandas, scikit-learn

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def load_data(train_file, test_file, target="y"):
    """
    Load training and test CSV files and separate input features from the target column.
    """
    train_data = pd.read_csv(train_file)
    test_data = pd.read_csv(test_file)

    x_train = train_data.drop(columns=[target])
    y_train = train_data[target]

    x_test = test_data.drop(columns=[target])
    y_test = test_data[target]

    return x_train, x_test, y_train, y_test


def evaluate_random_forest(model_name, train_file, test_file, n_estimators=100, max_depth=None, class_weight=None):
    """
    Train a Random Forest classifier and print accuracy, confusion matrix, FP rate, FN rate, and F1-score.
    """
    # Step 1: Load data
    x_train, x_test, y_train, y_test = load_data(train_file, test_file)

    # Step 2: Initialize and train the Random Forest model
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(x_train, y_train)

    # Step 3: Predict on training and testing sets
    train_pred = rf.predict(x_train)
    test_pred = rf.predict(x_test)

    # Step 4: Calculate training and testing accuracy
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    # Step 5: Compute the confusion matrix and extract TN, FP, FN, TP
    cm = confusion_matrix(y_test, test_pred)
    tn, fp, fn, tp = cm.ravel()

    # Step 6: Calculate False Positive Rate, False Negative Rate, and F1-Score
    fp_rate = fp / (fp + tn)
    fn_rate = fn / (fn + tp)
    f1 = f1_score(y_test, test_pred)

    # Step 7: Print results
    print(f"=== {model_name} ===")
    print(f"Train File:          {train_file} ({len(x_train)} rows)")
    print(f"Training Accuracy:   {train_acc * 100:.2f}%")
    print(f"Testing Accuracy:    {test_acc * 100:.2f}%")
    print(f"Confusion Matrix:\n{cm}")
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"False Positive Rate: {fp_rate * 100:.2f}%")
    print(f"False Negative Rate: {fn_rate * 100:.2f}%")
    print(f"F1-Score:            {f1:.4f}\n")


if __name__ == "__main__":

    # Stage 1: Cleaned Imbalanced Dataset (from dataset_cleaning.py)
    evaluate_random_forest(
        "Stage 1 - Clean Baseline (Default RF)",
        "bank_train_clean.csv",
        "bank_test_clean.csv",
        n_estimators=100
    )

    evaluate_random_forest(
        "Stage 1 - Clean Balanced + Depth Limit",
        "bank_train_clean.csv",
        "bank_test_clean.csv",
        n_estimators=100,
        max_depth=12,
        class_weight="balanced"
    )

    # Stage 2: Scaled & SMOTENC-Oversampled Dataset (from dataset_resampling.py)
    evaluate_random_forest(
        "Stage 2 - Scaled Baseline (Default RF)",
        "bank_train_baseline_scaled.csv",
        "bank_test_scaled.csv",
        n_estimators=100
    )

    evaluate_random_forest(
        "Stage 2 - SMOTENC Oversampled (Default RF)",
        "bank_train_smotenc_scaled.csv",
        "bank_test_scaled.csv",
        n_estimators=100
    )

    evaluate_random_forest(
        "Stage 2 - SMOTENC Oversampled + Depth Limit",
        "bank_train_smotenc_scaled.csv",
        "bank_test_scaled.csv",
        n_estimators=100,
        max_depth=12
    )