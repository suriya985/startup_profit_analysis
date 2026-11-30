import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv(r"C:\profitAnalysis\startup_data.csv")

# Select input and output columns
X = df[['RD_Spend', 'Administration', 'Marketing_Spend']]
y = df['Profit']

# Train regression model
model = LinearRegression()
model.fit(X, y)

# Calculate model performance
predicted = model.predict(X)
r2 = r2_score(y, predicted)

print("MULTIPLE LINEAR REGRESSION")
print("--------------------------")

print("Intercept:", model.intercept_)
print("R&D coefficient:", model.coef_[0])
print("Administration coefficient:", model.coef_[1])
print("Marketing coefficient:", model.coef_[2])

print("R2 Score:", r2)

# Predict profit for assignment inputs
new_data = pd.DataFrame([
    [21892.92, 81910.77, 164270.7],
    [23940.93, 96489.63, 137001.1]
], columns=['RD_Spend', 'Administration', 'Marketing_Spend'])

predictions = model.predict(new_data)

print("\nPROFIT PREDICTIONS")
for i, value in enumerate(predictions, 1):
    print(f"Record {i}: {value:.2f}")
import matplotlib.pyplot as plt

plt.scatter(df['RD_Spend'], df['Profit'])
plt.xlabel('R&D Spend')
plt.ylabel('Profit')
plt.title('R&D Spending vs Profit')
plt.savefig('rd_spend_profit.png')
plt.show()
plt.scatter(df['Administration'], df['Profit'])
plt.xlabel('Administration Spending')
plt.ylabel('Profit')
plt.title('Administration Spending vs Profit')
plt.savefig('administration_profit.png')
plt.show()
plt.scatter(df['Marketing_Spend'], df['Profit'])
plt.xlabel('Marketing Spending')
plt.ylabel('Profit')
plt.title('Marketing Spending vs Profit')
plt.savefig('marketing_profit.png')
plt.show()
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

y_pred = model.predict(X)

print("\nMODEL ERROR CHECK")
print("Mean Absolute Error:", mean_absolute_error(y, y_pred))
print("Root Mean Squared Error:", np.sqrt(mean_squared_error(y, y_pred)))

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

test_model = LinearRegression()
test_model.fit(X_train, y_train)

test_predictions = test_model.predict(X_test)

print("\nTEST DATA RESULTS")
print("Test R2 Score:", r2_score(y_test, test_predictions))
print("Test MAE:", mean_absolute_error(y_test, test_predictions))

import joblib

joblib.dump(model, 'profit_model.pkl')

print("Model saved successfully!")