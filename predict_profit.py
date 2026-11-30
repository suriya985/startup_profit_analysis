import joblib
import pandas as pd

# Load saved regression model
model = joblib.load('profit_model.pkl')

print("STARTUP PROFIT PREDICTION")
print("-------------------------")

rd = float(input("Enter R&D Spend: "))
admin = float(input("Enter Administration Spend: "))
marketing = float(input("Enter Marketing Spend: "))

new_data = pd.DataFrame(
    [[rd, admin, marketing]],
    columns=['RD_Spend', 'Administration', 'Marketing_Spend']
)

prediction = model.predict(new_data)

print("Predicted Profit:", round(prediction[0], 2))