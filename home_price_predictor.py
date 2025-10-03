import pandas as pd
import kagglehub
import numpy as np
import matplotlib.pyplot as plt
import os
import random

# Download latest version
path = kagglehub.dataset_download("yasserh/housing-prices-dataset")

#print("Path to dataset files:", path)

# Load your dataset from the downloaded Kaggle files
# Find the CSV file in the downloaded path
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
if not csv_files:
	raise FileNotFoundError('No CSV file found in the downloaded dataset directory.')
data_path = os.path.join(path, csv_files[0])
data = pd.read_csv(data_path)

# Example feature columns and target column

# Drop columns with only 'yes'/'no' values
drop_columns = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus']
X = data.drop(columns=drop_columns)
y = data['price']


# Split the data into training and testing sets

# Manual train/test split
test_size = 0.2
indices = list(range(len(X)))
random.seed(42)
random.shuffle(indices)
split = int(len(X) * (1 - test_size))
train_idx, test_idx = indices[:split], indices[split:]
X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# Create and train the model

# Add bias column to X_train and X_test
X_train_np = np.c_[np.ones(X_train.shape[0]), X_train.values]
X_test_np = np.c_[np.ones(X_test.shape[0]), X_test.values]
y_train_np = y_train.values

# Calculate weights using the normal equation: w = (X^T X)^(-1) X^T y
w = np.linalg.pinv(X_train_np.T @ X_train_np) @ X_train_np.T @ y_train_np

# Make predictions
predictions = X_test_np @ w

# Evaluate the model

# Manual mean squared error calculation
# MSE = mean((actual - predicted) ** 2), which measures the average squared difference between actual and predicted values
mse = np.mean((y_test.values - predictions) ** 2)
print(f'Mean Squared Error: {mse}')

# R^2 score calculation
ss_res = np.sum((y_test.values - predictions) ** 2)
ss_tot = np.sum((y_test.values - np.mean(y_test.values)) ** 2)
r2 = 1 - (ss_res / ss_tot)
print(f'R^2 Score: {r2 * 100:.2f}%')

# Scatter plot of actual vs. predicted prices
plt.figure(figsize=(8,6))
plt.scatter(y_test.values, predictions, alpha=0.6)
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.plot([y_test.values.min(), y_test.values.max()], [y_test.values.min(), y_test.values.max()], 'r--', label='Ideal Fit')
plt.legend()
plt.show()
# Example: Predict price for a new home (replace with actual feature values)
# new_home = pd.DataFrame({
#     'feature1': [value1],
#     'feature2': [value2],
#     # Add all required features except the dropped columns
# })
# new_home_np = np.c_[np.ones(new_home.shape[0]), new_home.values]
# predicted_price = new_home_np @ w
# print(f'Predicted Price: {predicted_price[0]}')
# print(f'Predicted Price: {predicted_price[0]}')
