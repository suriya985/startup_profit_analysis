import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv('startup_data.csv')

X = data[['RD_Spend', 'Administration', 'Marketing_Spend']]
y = data['Profit']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict profits
predictions = model.predict(X_test)

# Create comparison chart
plt.scatter(y_test, predictions)
plt.xlabel('Actual Profit')
plt.ylabel('Predicted Profit')
plt.title('Actual vs Predicted Profit')
plt.savefig('actual_vs_predicted_profit.png')
plt.show()

print("Evaluation chart saved successfully!")