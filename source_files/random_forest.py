# Random Forest
# Libraries: pandas, scikit-learn, matplotlib

import pandas as pd
import matplotlib.pyplot as plt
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


def evaluate_random_forest(model_name, short_label, train_file, test_file, n_estimators=100, max_depth=None, class_weight=None):
    """
    Train a Random Forest classifier, print all evaluation metrics, and return results for saving and plotting.
    """
    #  Load data
    x_train, x_test, y_train, y_test = load_data(train_file, test_file)

    #  Initialize and train the Random Forest model
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(x_train, y_train)

    # Predict on training and testing sets
    train_pred = rf.predict(x_train)
    test_pred = rf.predict(x_test)

    # Calculate training and testing accuracy
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    # Compute the confusion matrix and extract TN, FP, FN, TP
    cm = confusion_matrix(y_test, test_pred)
    tn, fp, fn, tp = cm.ravel()

    #Calculate False Positive Rate, False Negative Rate, and F1-Score
    fp_rate = fp / (fp + tn)
    fn_rate = fn / (fn + tp)
    f1 = f1_score(y_test, test_pred)

    #  Print results
    print(f"=== {model_name} ===")
    print(f"Train File:          {train_file} ({len(x_train)} rows)")
    print(f"Training Accuracy:   {train_acc * 100:.2f}%")
    print(f"Testing Accuracy:    {test_acc * 100:.2f}%")
    print(f"Confusion Matrix:\n{cm}")
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"False Positive Rate: {fp_rate * 100:.2f}%")
    print(f"False Negative Rate: {fn_rate * 100:.2f}%")
    print(f"F1-Score:            {f1:.4f}\n")

    return {
        "model_name": model_name,
        "short_label": short_label,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "train_acc": train_acc * 100,
        "test_acc": test_acc * 100,
        "cm": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fp_rate": fp_rate * 100,
        "fn_rate": fn_rate * 100,
        "f1": f1,
    }


def save_results_to_csv(results, output_file="random_forest_results.csv"):
    """
    Save all model evaluation metrics into a single CSV file.
    """
    rows = []
    for r in results:
        rows.append({
            "Model Configuration": r["model_name"],
            "Train Rows": r["train_rows"],
            "Test Rows": r["test_rows"],
            "Training Accuracy (%)": round(r["train_acc"], 2),
            "Testing Accuracy (%)": round(r["test_acc"], 2),
            "TN": r["tn"],
            "FP": r["fp"],
            "FN": r["fn"],
            "TP": r["tp"],
            "False Positive Rate (%)": round(r["fp_rate"], 2),
            "False Negative Rate (%)": round(r["fn_rate"], 2),
            "F1-Score": round(r["f1"], 4),
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)
    print(f"Saved CSV summary: {output_file}")


def plot_accuracy_line_graph(results, output_file="rf_accuracy_line_graph.png"):
    """
    Graph 1: Line graph comparing Training Accuracy vs. Testing Accuracy across stages.
    """
    labels = [r["short_label"] for r in results]
    train_accs = [r["train_acc"] for r in results]
    test_accs = [r["test_acc"] for r in results]
    x = range(len(labels))

    fig, ax = plt.subplots(figsize=(10, 5.5))

    ax.plot(x, train_accs, marker="o", linewidth=2.5, markersize=8, color="#1f4e78", label="Training Accuracy (%)")
    ax.plot(x, test_accs, marker="s", linewidth=2.5, markersize=8, color="#d95f02", label="Testing Accuracy (%)")
    ax.fill_between(x, test_accs, train_accs, color="#1f4e78", alpha=0.08, label="Train-Test Gap (Overfitting)")

    for i, (tr, te) in enumerate(zip(train_accs, test_accs)):
        ax.annotate(f"{tr:.2f}%", (i, tr), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=9.5, fontweight="bold", color="#1f4e78")
        ax.annotate(f"{te:.2f}%", (i, te), textcoords="offset points", xytext=(0, -15),
                    ha="center", fontsize=9.5, fontweight="bold", color="#d95f02")

    ax.set_title("Random Forest: Training vs. Testing Accuracy Across Stages", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(84, 103.5)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower left", frameon=True, fontsize=10)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    print(f"Saved Graph 1: {output_file}")
    plt.show()


def plot_confusion_matrix_comparison(results, output_file="rf_confusion_matrix_comparison.png"):
    """
    Graph 2: Confusion Matrix comparison across all 5 stages + FP/FN error rate trend.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    cell_tags = [["TN", "FP"], ["FN", "TP"]]

    # Subplots 1 to 5: 2x2 Confusion Matrix heatmap for each stage
    for idx, r in enumerate(results):
        ax = axes[idx]
        cm = r["cm"]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=7500)

        for row in range(2):
            for col in range(2):
                val = cm[row, col]
                text_color = "white" if val > 3800 else "black"
                ax.text(col, row, f"{cell_tags[row][col]}\n{val:,}",
                        ha="center", va="center", fontsize=11, fontweight="bold", color=text_color)

        title_clean = r["short_label"].replace("\n", " ")
        ax.set_title(f"{title_clean}\n(FPR: {r['fp_rate']:.2f}% | FNR: {r['fn_rate']:.2f}%)",
                     fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred: No (0)", "Pred: Yes (1)"], fontsize=9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Actual: No (0)", "Actual: Yes (1)"], fontsize=9)

    # Subplot 6: Line comparison of False Positive Rate vs. False Negative Rate across stages
    ax_last = axes[5]
    short_names = ["S1 Base", "S1 Bal+D12", "S2 Scaled", "S2 SMOTENC", "S2 SMO+D12"]
    fprs = [r["fp_rate"] for r in results]
    fnrs = [r["fn_rate"] for r in results]
    x = range(len(short_names))

    ax_last.plot(x, fnrs, marker="o", linewidth=2.2, color="#c0392b", label="FNR (Missed Yes %)")
    ax_last.plot(x, fprs, marker="s", linewidth=2.2, color="#2980b9", label="FPR (False Alarm %)")

    for i, (fn_v, fp_v) in enumerate(zip(fnrs, fprs)):
        fn_offset = 8 if fn_v >= fp_v else -14
        fp_offset = -14 if fn_v >= fp_v else 8
        ax_last.annotate(f"{fn_v:.1f}%", (i, fn_v), textcoords="offset points", xytext=(0, fn_offset),
                         ha="center", fontsize=8.5, fontweight="bold", color="#c0392b")
        ax_last.annotate(f"{fp_v:.1f}%", (i, fp_v), textcoords="offset points", xytext=(0, fp_offset),
                         ha="center", fontsize=8.5, fontweight="bold", color="#2980b9")

    ax_last.set_title("Error Rate Trend Across Stages (FPR vs. FNR)", fontsize=10.5, fontweight="bold", pad=8)
    ax_last.set_ylabel("Error Rate (%)", fontsize=9.5)
    ax_last.set_xticks(list(x))
    ax_last.set_xticklabels(short_names, fontsize=8.5, rotation=15)
    ax_last.set_ylim(-5, 68)
    ax_last.grid(True, linestyle="--", alpha=0.45)
    ax_last.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle("Random Forest: Confusion Matrix & Error Rate Comparison Across Stages (8,238 Test Rows)",
                 fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_file, dpi=300)
    print(f"Saved Graph 2: {output_file}")
    plt.show()


if __name__ == "__main__":
    results = []

    # Stage 1: Cleaned Imbalanced Dataset (from dataset_cleaning.py)
    results.append(evaluate_random_forest(
        "Stage 1 - Clean Baseline (Default RF)",
        "Stage 1:\nClean Baseline",
        "bank_train_clean.csv",
        "bank_test_clean.csv",
        n_estimators=100
    ))

    results.append(evaluate_random_forest(
        "Stage 1 - Clean Balanced + Depth Limit",
        "Stage 1:\nBalanced + Depth 12",
        "bank_train_clean.csv",
        "bank_test_clean.csv",
        n_estimators=100,
        max_depth=12,
        class_weight="balanced"
    ))

    # Stage 2: Scaled & SMOTENC-Oversampled Dataset (from dataset_resampling.py)
    results.append(evaluate_random_forest(
        "Stage 2 - Scaled Baseline (Default RF)",
        "Stage 2:\nScaled Baseline",
        "bank_train_baseline_scaled.csv",
        "bank_test_scaled.csv",
        n_estimators=100
    ))

    results.append(evaluate_random_forest(
        "Stage 2 - SMOTENC Oversampled (Default RF)",
        "Stage 2:\nSMOTENC Default",
        "bank_train_smotenc_scaled.csv",
        "bank_test_scaled.csv",
        n_estimators=100
    ))

    results.append(evaluate_random_forest(
        "Stage 2 - SMOTENC Oversampled + Depth Limit",
        "Stage 2:\nSMOTENC + Depth 12",
        "bank_train_smotenc_scaled.csv",
        "bank_test_scaled.csv",
        n_estimators=100,
        max_depth=12
    ))

    # Save all 5 runs to one CSV file and generate both graphs
    save_results_to_csv(results, output_file="random_forest_results.csv")
    plot_accuracy_line_graph(results)
    plot_confusion_matrix_comparison(results)