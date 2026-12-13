"""Bank marketing: compare baseline, weighted and SMOTENC logistic regression.
Run dataset_resampling.py first, then run this script in the CSV directory.
Dependencies: pandas, numpy, scikit-learn, matplotlib.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay, RocCurveDisplay,
    PrecisionRecallDisplay)


def evaluate_model(model, X_train, y_train, X_test, y_test, name):
    # Evaluate every model on the same original training and test observations.
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    print(f'\n{name}\n{classification_report(y_test, pred, zero_division=0)}')
    return {
        'Model': name,
        'Training Accuracy': accuracy_score(y_train, model.predict(X_train)),
        'Test Accuracy': accuracy_score(y_test, pred),
        'Precision': precision_score(y_test, pred, zero_division=0),
        'Recall': recall_score(y_test, pred, zero_division=0),
        'F1 Score': f1_score(y_test, pred, zero_division=0),
        'Specificity': tn / (tn + fp),
        'False Positive Rate': fp / (fp + tn),
        'False Negative Rate': fn / (fn + tp),
        'ROC AUC': roc_auc_score(y_test, prob),
        'Average Precision': average_precision_score(y_test, prob),
        'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
    }


def main():
    # 1. Load the shared datasets. Numerical features are already standardized.
    train = pd.read_csv('bank_train_baseline_scaled.csv')
    smote = pd.read_csv('bank_train_smotenc_scaled.csv')
    test = pd.read_csv('bank_test_scaled.csv')

    # The target y is 1 for subscription and 0 otherwise.
    X_train, y_train = train.drop(columns='y'), train['y']
    X_smote, y_smote = smote.drop(columns='y'), smote['y']
    X_test, y_test = test.drop(columns='y'), test['y']

    # Verify feature alignment and valid binary targets before fitting.
    for X, y in [(X_train, y_train), (X_smote, y_smote), (X_test, y_test)]:
        if not X.columns.equals(X_train.columns):
            raise ValueError('Feature columns do not match the baseline training data.')
        if not np.isfinite(X.to_numpy(dtype=float)).all() or set(y.unique()) != {0, 1}:
            raise ValueError('Invalid features or binary labels.')
        print(f'Dataset shape: {X.shape}; class counts: {y.value_counts().to_dict()}')

    # 2. Train three models using identical solver and regularization settings.
    settings = dict(max_iter=2000, random_state=42, solver='lbfgs')
    baseline = LogisticRegression(**settings)
    weighted = LogisticRegression(class_weight='balanced', **settings)
    resampled = LogisticRegression(**settings)
    baseline.fit(X_train, y_train)
    weighted.fit(X_train, y_train)  # Upweight minority-class errors.
    resampled.fit(X_smote, y_smote)  # Train on synthetic balanced observations.
    models = {'Baseline': baseline, 'Class Weighted': weighted, 'SMOTENC': resampled}

    # 3. Compare models at the default classification threshold of 0.5.
    results = pd.DataFrame([evaluate_model(model, X_train, y_train, X_test, y_test, name)
                            for name, model in models.items()])
    print('\nModel comparison:\n', results.round(4).to_string(index=False))
    results.to_csv('logistic_regression_results.csv', index=False)

    # 4. Save confusion matrices and ROC / precision-recall curves.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (name, model) in zip(axes, models.items()):
        ConfusionMatrixDisplay.from_estimator(model, X_test, y_test,
            labels=[0, 1], display_labels=['No', 'Yes'], ax=ax, colorbar=False)
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig('lr_confusion_matrices.png', dpi=160)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], '--', label='Random classifier')
    ax.set_title('ROC Curve Comparison')
    ax.legend()
    fig.tight_layout()
    fig.savefig('lr_roc_curves.png', dpi=160)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model in models.items():
        PrecisionRecallDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.axhline(y_test.mean(), linestyle='--', label='No-skill baseline')
    ax.set_title('Precision-Recall Curve Comparison')
    ax.legend()
    fig.tight_layout()
    fig.savefig('lr_precision_recall.png', dpi=160)

    # Compare metrics visually; accuracy alone can obscure minority-class errors.
    metrics = ['Test Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC', 'Average Precision']
    ax = results.set_index('Model')[metrics].T.plot(kind='bar', figsize=(12, 6), rot=0)
    ax.set(ylabel='Score', ylim=(0, 1), title='Logistic Regression Performance')
    ax.figure.tight_layout()
    ax.figure.savefig('lr_metric_comparison.png', dpi=160)

    # 5. Interpret baseline coefficients as conditional predictive associations.
    # For standardized numeric features, odds ratios refer to a one-SD increase;
    # for dummy variables, they refer to the omitted reference category.
    coefficients = pd.DataFrame({'Feature': X_train.columns, 'Coefficient': baseline.coef_[0]})
    coefficients['Odds Ratio'] = np.exp(coefficients['Coefficient'])
    coefficients['Absolute Coefficient'] = coefficients['Coefficient'].abs()
    coefficients = coefficients.sort_values('Absolute Coefficient', ascending=False)
    coefficients.to_csv('logistic_regression_coefficients.csv', index=False)
    print('\nTop coefficients:\n', coefficients.head(15).to_string(index=False))
    top = coefficients.head(15).sort_values('Coefficient')
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top['Feature'], top['Coefficient'])
    ax.axvline(0)
    ax.set(xlabel='Coefficient', title='Top 15 Baseline Coefficients')
    fig.tight_layout()
    fig.savefig('lr_coefficients.png', dpi=160)
    plt.close('all')


if __name__ == '__main__':
    main()
