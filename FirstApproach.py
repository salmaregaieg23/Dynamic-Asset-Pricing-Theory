import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# 1. Define and verify the file path
data_file = 'DAPTProject.xlsx'
if not os.path.exists(data_file):
   raise FileNotFoundError(f"Data file not found: {data_file}")


# 2. Load each sheet with correct sheet names and parse dates
fixing_df = pd.read_excel(data_file, sheet_name='Fixing', parse_dates=['Exchange Date'])
ib_df     = pd.read_excel(data_file, sheet_name='IBrates', parse_dates=['Date'])
g10_df    = pd.read_excel(data_file, sheet_name='CurrenciesBaskets', parse_dates=['Date'])


# 3. Rename columns for clarity
fixing_df = fixing_df.rename(columns={'Exchange Date': 'Date', 'Mid Price': 'Fixing_Mid'})
ib_df     = ib_df.rename(columns={'USD': 'IB_USD'})
g10_df    = g10_df.rename(columns={'EUR': 'EURUSD', 'GBP': 'GBPUSD', 'JPY': 'USDJPY'})


# 4. Merge datasets on 'Date'
df = fixing_df[['Date', 'Fixing_Mid']]
df = df.merge(ib_df[['Date', 'IB_USD']], on='Date', how='inner')
df = df.merge(g10_df[['Date', 'EURUSD', 'GBPUSD', 'USDJPY']], on='Date', how='inner')


# 5. Set 'Date' as index
df.set_index('Date', inplace=True)


# 6. Compute daily log returns
log_returns = np.log(df / df.shift(1)).dropna()


# 7. Create indexed series at 100 for comparison
indexed = np.exp(log_returns.cumsum())


# 8. Helper to format date axis
def format_date_axis(ax):
   locator = mdates.AutoDateLocator()
   formatter = mdates.ConciseDateFormatter(locator)
   ax.xaxis.set_major_locator(locator)
   ax.xaxis.set_major_formatter(formatter)
   plt.setp(ax.get_xticklabels(), rotation=45, ha='right')


# 9. Plot normalized indexed series (baseline 100)
fig, ax = plt.subplots(figsize=(12, 6))
for col in ['EURUSD', 'GBPUSD', 'USDJPY']:
   ax.plot(indexed.index, indexed[col], label=col)
ax.set_title('Normalized FX Rates (Indexed to 100, Log Returns)')
ax.set_xlabel('Date')
ax.set_ylabel('Index Value (100 = start)')
ax.legend()
format_date_axis(ax)
plt.tight_layout()
plt.show()


# 10. Plot daily log returns
fig, ax = plt.subplots(figsize=(12, 6))
for col in ['EURUSD', 'GBPUSD', 'USDJPY']:
   ax.plot(log_returns.index, log_returns[col]*100, label=col)
ax.set_title('Daily Log Returns of FX Rates')
ax.set_xlabel('Date')
ax.set_ylabel('Log Return (%)')
ax.legend()
format_date_axis(ax)
plt.tight_layout()
plt.show()


# 11. ADF Test, ACF, and PACF
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


# ADF Test
#print("\n=== Augmented Dickey-Fuller Test Results ===")
for col in log_returns.columns:
   result = adfuller(log_returns[col])
   #print(f"\n{col}:")
   #print(f"ADF Statistic: {result[0]:.4f}")
   #print(f"p-value: {result[1]:.4f}")
   #for key, value in result[4].items():
      #print(f"Critical Value ({key}): {value:.4f}")


# ACF and PACF plots
#for col in ['EURUSD', 'GBPUSD', 'USDJPY']:
   #fig, axes = plt.subplots(2, 1, figsize=(10, 6))
   #plot_acf(log_returns[col], ax=axes[0], lags=40, title=f"ACF - {col}")
   #plot_pacf(log_returns[col], ax=axes[1], lags=40, title=f"PACF - {col}")
   #plt.tight_layout()
   #plt.show()






   from sklearn.linear_model import SGDRegressor
   from sklearn.preprocessing import StandardScaler
   from sklearn.pipeline import make_pipeline


   # 1. Prepare features and target (log returns)
   x_cols = ['EURUSD', 'GBPUSD', 'USDJPY']
   y_col = 'Fixing_Mid'


   X = log_returns[x_cols].copy()
   y = log_returns[y_col].copy()


   # 2. Standardize both X and y
   x_scaler = StandardScaler()
   y_scaler = StandardScaler()


   X_scaled = x_scaler.fit_transform(X)
   y_scaled = y_scaler.fit_transform(y.values.reshape(-1, 1)).flatten()


   # 3. Initialize SGDRegressor model
   model = SGDRegressor(max_iter=1, tol=None, penalty=None, eta0=0.05, learning_rate='constant', fit_intercept=True,
                        warm_start=True)


   # 4. Time-varying weight estimation using partial_fit
   weights = []
   predictions = []
   predicted_levels = []


   # Initialize model
   model.partial_fit(X_scaled[[0]], [y_scaled[0]])


   # Initial Fixing level
   previous_fixing = df[y_col].iloc[0]


   for t in range(1, len(X_scaled)):
       model.partial_fit(X_scaled[[t - 1]], [y_scaled[t - 1]])
       pred_scaled = model.predict(X_scaled[[t]])[0]
       pred_log_return = y_scaler.inverse_transform([[pred_scaled]])[0, 0]
       predictions.append(pred_log_return)
       weights.append(model.coef_)


       # Reconstruct predicted level
       predicted_level = previous_fixing * np.exp(pred_log_return)
       predicted_levels.append(predicted_level)


       # Update previous fixing
       previous_fixing = df[y_col].iloc[t]


   # 5. Convert weights to DataFrame
   weights_df = pd.DataFrame(weights, columns=x_cols, index=X.index[1:])


   # 6. Plot time-varying weights
   plt.figure(figsize=(12, 6))
   for col in weights_df.columns:
       plt.plot(weights_df.index, weights_df[col], label=col)
   plt.title("Estimated Time-Varying Weights")
   plt.xlabel("Date")
   plt.ylabel("Weight")
   plt.legend()
   plt.tight_layout()
   plt.show()


   # 7. Plot actual vs predicted log returns
   pred_df = pd.DataFrame({
       'Actual Log Return': y.iloc[1:],
       'Predicted Log Return': predictions
   }, index=X.index[1:])


   plt.figure(figsize=(12, 6))
   plt.plot(pred_df.index, pred_df['Actual Log Return'], label='Actual')
   plt.plot(pred_df.index, pred_df['Predicted Log Return'], label='Predicted', alpha=0.75)
   plt.title("Actual vs Predicted Log Returns of USD/TND")
   plt.xlabel("Date")
   plt.ylabel("Log Return")
   plt.legend()
   plt.tight_layout()
   plt.show()


   # 8. Plot actual vs reconstructed levels
   actual_levels = df[y_col].iloc[1:len(predicted_levels) + 1]
   predicted_level_df = pd.DataFrame({
       'Actual Level': actual_levels.values,
       'Predicted Level': predicted_levels
   }, index=actual_levels.index)


   plt.figure(figsize=(12, 6))
   plt.plot(predicted_level_df.index, predicted_level_df['Actual Level'], label='Actual Fixing')
   plt.plot(predicted_level_df.index, predicted_level_df['Predicted Level'], label='Predicted Fixing', alpha=0.75)
   plt.title("Actual vs Predicted Fixing Levels of USD/TND")
   plt.xlabel("Date")
   plt.ylabel("Exchange Rate Level")
   plt.legend()
   plt.tight_layout()
   plt.show()
