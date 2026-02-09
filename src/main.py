# ================================
# SALES FORECASTING PROJECT
# ================================

# --------- Imports ----------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------- STEP 1: Load dataset ----------
df = pd.read_csv(r"C:\Users\haris_sc5r5pv\OneDrive\Desktop\projects\AM sales\data\AM sales_student project .csv")

print("Raw Data Loaded")
print(df.head())
print(df.shape)


# --------- STEP 2: Fix column headers ----------
df.columns = df.iloc[0]
df = df[1:]

df.rename(columns={
    'Part No.': 'Part_No',
    'Part Desc': 'Part_Desc'
}, inplace=True)

print("\nCleaned Headers")
print(df.head())


# --------- STEP 3: Convert sales values to numeric ----------
for col in df.columns[2:]:
    df[col] = df[col].astype(str).str.replace(',', '')
    df[col] = pd.to_numeric(df[col], errors='coerce')

print("\nNumeric Conversion Check")
print(df.iloc[:5, :6])


# --------- STEP 4: Convert wide to long (time-series format) ----------
df_long = df.melt(
    id_vars=['Part_No', 'Part_Desc'],
    var_name='Month',
    value_name='Sales'
)

print("\nLong Format Data")
print(df_long.head())


# --------- STEP 5: Fix Month column ----------
df_long['Month'] = df_long['Month'].str.replace('Corono Lockdown ', '')
df_long['Month'] = pd.to_datetime(df_long['Month'], format='%b %Y')
df_long['Sales'] = df_long['Sales'].fillna(0)

print("\nData Types")
print(df_long.dtypes)


# --------- STEP 6: Aggregate monthly sales ----------
monthly_sales = (
    df_long
    .groupby('Month')['Sales']
    .sum()
    .reset_index()
    .sort_values('Month')
)

print("\nMonthly Aggregated Sales")
print(monthly_sales.tail())


# --------- STEP 7: Plot monthly sales ----------
plt.figure()
plt.plot(monthly_sales['Month'], monthly_sales['Sales'])
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# --------- STEP 8: Train-Test Split ----------
train = monthly_sales.iloc[:-3]
test = monthly_sales.iloc[-3:]

print("\nTrain Period:", train['Month'].min(), "to", train['Month'].max())
print("Test Period:", test['Month'].min(), "to", test['Month'].max())


# --------- STEP 9: Train SARIMA on training data ----------
model = SARIMAX(
    train['Sales'],
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 12)
)

results = model.fit(disp=False)


# --------- STEP 10: Evaluate on test data ----------
test_forecast = results.get_forecast(steps=3)

test_pred = test_forecast.predicted_mean.values
test_actual = test['Sales'].values

mae = mean_absolute_error(test_actual, test_pred)
rmse = np.sqrt(mean_squared_error(test_actual, test_pred))
mape = np.mean(np.abs((test_actual - test_pred) / test_actual)) * 100

print("\nModel Evaluation Metrics")
print("MAE :", mae)
print("RMSE:", rmse)
print("MAPE:", mape, "%")


# --------- STEP 11: Retrain on full dataset ----------
final_model = SARIMAX(
    monthly_sales['Sales'],
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 12)
)

final_results = final_model.fit(disp=False)


# --------- STEP 12: Forecast next 3 months ----------
final_forecast = final_results.get_forecast(steps=3)

forecast_index = pd.date_range(
    start=monthly_sales['Month'].iloc[-1] + pd.DateOffset(months=1),
    periods=3,
    freq='MS'
)

forecast_df = pd.DataFrame({
    'Month': forecast_index,
    'Predicted_Sales': final_forecast.predicted_mean
})


# --------- STEP 13: Confidence Intervals ----------
conf_int = final_forecast.conf_int()

forecast_df['Lower_Bound'] = conf_int.iloc[:, 0].values
forecast_df['Upper_Bound'] = conf_int.iloc[:, 1].values

print("\nFinal 3-Month Sales Forecast")
print(forecast_df)


# --------- STEP 14: Plot final forecast ----------
plt.figure()
plt.plot(monthly_sales['Month'], monthly_sales['Sales'], label='Historical')
plt.plot(forecast_df['Month'], forecast_df['Predicted_Sales'], label='Forecast')

plt.fill_between(
    forecast_df['Month'],
    forecast_df['Lower_Bound'],
    forecast_df['Upper_Bound'],
    alpha=0.3
)

plt.legend()
plt.title("Sales Forecast for Next 3 Months with Confidence Intervals")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

import os
os.makedirs("output", exist_ok=True)
# STEP 15: Save forecast to CSV
forecast_df.to_csv(
    "output/sales_forecast_next_3_months.csv",
    index=False
)

print("CSV file saved: output/sales_forecast_next_3_months.csv")
