import pandas as pd

results = pd.DataFrame({
    'Startup': ['Startup 1', 'Startup 2'],
    'Predicted_Profit': [70037.90, 70554.57]
})

results.to_csv('prediction_results.csv', index=False)

print("Prediction results saved successfully!")
print(results)