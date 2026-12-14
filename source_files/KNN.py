#KNN

#Libraries: Pandas, numpy

import pandas as pd
import numpy as np

def load_data(train, test, target="y"):
    """
        Load training and test data, separating features from labels.
    """
    # Load the training and test data files
    train_data = pd.read_csv(train)
    test_data = pd.read_csv(test)

    # Select all columns except the target column as features
    features = train_data.drop(columns=[target]).columns.tolist()

    # Convert feature columns to numpy arrays for distance calculations
    x_train = train_data[features].to_numpy(dtype=float)
    x_test = test_data[features].to_numpy(dtype=float)

    # Convert target columns to numpy arrays
    y_train = train_data[target].to_numpy(dtype=int)
    y_test = test_data[target].to_numpy(dtype=int)

    return x_train, x_test, y_train, y_test

def euclidean_distance(x_train, observation):
    """
        Calculate Euclidean distances from all training observations to one observation.
    """
    differences = x_train - observation

    # Square the differences in place to reduce memory usage
    np.square(differences, out=differences)

    totals = np.sum(differences, axis=1)

    return np.sqrt(totals)

def get_neighbors(distances, max_k):
    """
        Return the indices of the nearest max_k training observations.
    """
    # Find the distance of the kth nearest neighbor
    threshold = np.partition(distances, max_k - 1)[max_k - 1]

    # Retrieve observations closer than the threshold
    closer = np.flatnonzero(distances < threshold)

    # Retrieve observations tied at the threshold
    tied = np.flatnonzero(distances == threshold)

    # Select enough tied observations to reach max_k
    remaining = max_k - len(closer)

    nearest_indices = np.concatenate(
        [closer, tied[:remaining]]
    )

    # Sort only the selected neighbors by distance
    order = np.argsort(distances[nearest_indices], kind="stable")

    return nearest_indices[order]

def prediction(nearest_indices, y_train, k):
    """
        Predict the label based on the majority class among the k nearest neighbors.
    """
    # Initialize counters for both classes
    zero_count = 0
    one_count = 0

    # Go through the first k nearest neighbors
    for i in nearest_indices[:k]:

        # Check the corresponding training label and increase its count
        if y_train[i] == 0:
            zero_count += 1
        elif y_train[i] == 1:
            one_count += 1

    # Return -1 if both classes have the same number of votes
    if zero_count == one_count:
        return -1
    # Return the class with the majority of votes
    if zero_count > one_count:
        return 0
    else:
        return 1

def predict_all(x_train, x_test, y_train, k_values):
    """
        Generate predictions for all test observations for each value of k.
    """
    # Store predictions separately for each k value
    predictions = {k: [] for k in k_values}

    # Determine the largest k value
    max_k = max(k_values)

    # Go through every test observation
    for i, observation in enumerate(x_test, start=1):

        # Display progress every 1000 observations
        if i % 1000 == 0:
            print(f"Processed {i}/{len(x_test)} observations",
                flush=True)

        # Calculate distances to all training observations
        distances = euclidean_distance(x_train, observation)

        # Find the nearest neighbors using the largest k value
        nearest_indices = get_neighbors(distances, max_k)

        # Generate a prediction for each k value
        for k in k_values:
            predicted = prediction(nearest_indices, y_train, k)
            predictions[k].append(predicted)

    # Convert each list of predictions into a numpy array
    return {k: np.array(labels) for k, labels in predictions.items()}

def confusion_matrix(y_actual, y_predicted):
    """
        Calculate the true negatives, false positives, false negatives, and true positives.
    """
    # Actual and predicted labels are both 0
    tn = np.sum((y_actual == 0) & (y_predicted == 0))

    # Actual label is 0, but predicted label is 1
    fp = np.sum((y_actual == 0) & (y_predicted == 1))

    # Actual label is 1, but predicted label is 0
    fn = np.sum((y_actual == 1) & (y_predicted == 0))

    # Actual and predicted labels are both 1
    tp = np.sum((y_actual == 1) & (y_predicted == 1))

    return tn, fp, fn, tp

def evaluate(y_actual, y_predicted):
    """
        Calculate classification performance metrics using the confusion matrix.
    """

    # Ensure predictions and actual labels are compatible
    if y_actual.shape != y_predicted.shape:
        raise ValueError("Actual and predicted labels must have matching shapes")

    # Only binary labels are supported
    if not np.isin(y_actual, [0, 1]).all() or not np.isin(y_predicted, [0, 1]).all():
        raise ValueError("Labels must be either 0 or 1")

    # Retrieve confusion matrix values
    tn, fp, fn, tp = confusion_matrix(y_actual, y_predicted)

    # Calculate overall classification accuracy
    accuracy = (tp + tn) / len(y_actual)

    # Calculate precision and recall, avoiding division by zero
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0

    # Calculate F1-score
    f1 = (2 * tp) / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else 0

    # Calculate false positive and false negative rates
    fpr = fp / (fp + tn) if fp + tn > 0 else 0
    fnr = fn / (fn + tp) if fn + tp > 0 else 0

    # Return all evaluation metrics
    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "FPR": fpr,
        "FNR": fnr
    }

def run_experiment(name, train_file, test_file, k_values):
    """
        Run and evaluate KNN on a specified training and testing dataset.
    """

    # Load the corresponding training and testing datasets
    x_train, x_test, y_train, y_test = load_data(
        train_file, test_file
    )

    print(f"\nRunning experiment: {name}")
    print(f"Training observations: {len(x_train)}")
    print(f"Testing observations: {len(x_test)}")

    # Generate predictions for the entire test dataset
    predictions = predict_all(
        x_train, x_test, y_train, k_values
    )

    results = []

    # Evaluate the predictions for each k value
    for k, labels in predictions.items():

        metrics = evaluate(y_test, labels)

        # Store experiment information and evaluation metrics
        results.append({
            "Experiment": name,
            "Training Rows": len(x_train),
            "Testing Rows": len(x_test),
            "k": k,
            **metrics
        })

        print(f"\nk = {k}")
        print(f"Accuracy: {metrics['Accuracy']:.2%}")
        print(f"Precision: {metrics['Precision']:.2%}")
        print(f"Recall: {metrics['Recall']:.2%}")
        print(f"F1-Score: {metrics['F1']:.4f}")
        print(f"False Positive Rate: {metrics['FPR']:.2%}")
        print(f"False Negative Rate: {metrics['FNR']:.2%}")

        print(
            f"TN: {metrics['TN']} | "
            f"FP: {metrics['FP']} | "
            f"FN: {metrics['FN']} | "
            f"TP: {metrics['TP']}"
        )

    return results

def training_accuracy(x_train, y_train, k_values):
    """
        Calculate training accuracy for each value of k.
    """
    results = {}
    # Use the training dataset for both training and prediction
    predictions = predict_all(
        x_train, x_train, y_train, k_values
    )
    # Compare predicted labels against actual training labels
    for k, labels in predictions.items():
        results[k] = np.mean(labels == y_train)

    return results

def training_accuracy(x_train, y_train, k_values):
    """
        Calculate training accuracy for each value of k.
    """

    # Predict the labels of the training observations
    predictions = predict_all(
        x_train, x_train, y_train, k_values
    )

    # Calculate the accuracy for each k value
    results = {}

    for k, labels in predictions.items():
        results[k] = np.mean(labels == y_train)

    return results

#Testing
if __name__ == "__main__":

    k_values = [1, 5, 11, 21, 41]

    experiments = [
        (
            "Clean Baseline",
            "bank_train_clean.csv",
            "bank_test_clean.csv"
        ),
        (
            "Scaled Baseline",
            "bank_train_baseline_scaled.csv",
            "bank_test_scaled.csv"
        ),
        (
            "SMOTENC Balanced",
            "bank_train_smotenc_scaled.csv",
            "bank_test_scaled.csv"
        )
    ]

    all_training_results = []

    for name, train_file, test_file in experiments:

        print(f"\nCalculating training accuracy: {name}")

        x_train, x_test, y_train, y_test = load_data(
            train_file, test_file
        )

        results = training_accuracy(
            x_train, y_train, k_values
        )

        for k, score in results.items():

            print(f"k = {k} | Training Accuracy: {score:.2%}")

            all_training_results.append({
                "Experiment": name,
                "k": k,
                "Training Accuracy": score
            })

        # Save completed training results after each experiment
        pd.DataFrame(all_training_results).to_csv(
            "knn_training_results.csv", index=False
        )

    # Load previously calculated testing results
    test_results = pd.read_csv("knn_results.csv")

    training_results = pd.DataFrame(all_training_results)

    # Combine training and testing results
    final_results = test_results.merge(
        training_results,
        on=["Experiment", "k"],
        validate="one_to_one"
    )

    final_results.to_csv("knn_final_results.csv", index=False)

    print("\nAll KNN results saved to knn_final_results.csv")
