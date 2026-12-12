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
        Calculate Euclidean distances from all training observations to one test observation.
    """
    differences = x_train - observation
    squared = differences ** 2
    totals = np.sum(squared, axis=1)
    return np.sqrt(totals)

def get_neighbors(distances, max_k):
    """
        Return the indices of the nearest max_k training observations.
    """
    return np.argsort(distances, kind="stable")[:max_k]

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
    for observation in x_test:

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

#Testing
if __name__ == "__main__":

    x_train, x_test, y_train, y_test = load_data(
        "bank_train_baseline_scaled.csv",
        "bank_test_scaled.csv"
    )

    k_values = [1, 5, 11, 21, 41]

    # Test KNN on the first 100 observations
    predictions = predict_all(
        x_train,
        x_test[:100],
        y_train,
        k_values
    )

    for k, labels in predictions.items():
        print(f"k = {k} | Predictions: {labels.shape}")
        print(f"First 10 predictions: {labels[:10]}")