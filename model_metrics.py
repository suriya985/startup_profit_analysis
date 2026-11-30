import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Load dataset
data = pd.read_csv('startup_data.csv')

X = data[['RD_Spend', 'Administration', 'Marketing_Spend']]
y = data['Profit']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Calculate performance
train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

metrics = pd.DataFrame({
    'Metric': ['Training R2', 'Testing R2', 'Training MAE', 'Testing MAE'],
    'Value': [
        r2_score(y_train, train_predictions),
        r2_score(y_test, test_predictions),
        mean_absolute_error(y_train, train_predictions),
        mean_absolute_error(y_test, test_predictions)
    ]
})

metrics.to_csv('model_metrics.csv', index=False)

print(metrics)
print("Model metrics saved successfully!")