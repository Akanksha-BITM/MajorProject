import pandas as pd
import math
import random
import statistics
import csv

# Load dataset
df = pd.read_csv("lab5.csv", header=None)
dataset = df.values.tolist()

# Log probability function
def cal_probability(x, mean, stdev):
    if stdev == 0:
        return 0
    exponent = -((x - mean) ** 2) / (2 * stdev ** 2)
    return exponent - math.log(math.sqrt(2 * math.pi) * stdev)

def run_model():
    data = dataset.copy()

    # Add noise for variation
    for row in data:
        for i in range(len(row)-1):
            row[i] += random.uniform(-3, 3)

    dataset_size = len(data)
    train_size = int(0.6 * dataset_size)

    X_train = []
    X_test = data.copy()

    training_indexes = random.sample(range(dataset_size), train_size)

    for i in training_indexes:
        X_train.append(data[i])
        X_test.remove(data[i])

    # Separate classes
    classes = {}
    for sample in X_train:
        label = int(sample[-1])
        if label not in classes:
            classes[label] = []
        classes[label].append(sample)

    # Calculate mean and std
    summaries = {}
    for classValue, training_data in classes.items():
        summary = []
        for attribute in zip(*training_data):
            if len(attribute) > 1:
                summary.append((statistics.mean(attribute), statistics.stdev(attribute)))
            else:
                summary.append((attribute[0], 1))
        del summary[-1]
        summaries[classValue] = summary

    # Prediction
    predictions = []

    for row in X_test:
        probabilities = {}

        for classValue, classSummary in summaries.items():
            probabilities[classValue] = 0

            for i, attr in enumerate(classSummary):
                probabilities[classValue] += cal_probability(row[i], attr[0], attr[1])

        best_label = max(probabilities, key=probabilities.get)
        predictions.append(best_label)

    # Accuracy
    correct = 0
    for i in range(len(X_test)):
        if X_test[i][-1] == predictions[i]:
            correct += 1

    return (correct / len(X_test)) * 100


# Run 100 times
accuracies = []

for i in range(100):
    acc = run_model()
    accuracies.append(acc)

# Save results
with open("accuracy_results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Run", "Accuracy"])
    for i, acc in enumerate(accuracies):
        writer.writerow([i+1, acc])

print("Done! File saved as accuracy_results.csv")

print("Average Accuracy:", sum(accuracies)/len(accuracies))
print("Max Accuracy:", max(accuracies))
print("Min Accuracy:", min(accuracies))