# Dataset creation for ML-based dynamic weight prediction
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error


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
df.set_index('Date', inplace=True)


# 5. Compute simple returns (not log)
df_returns = df.pct_change().dropna()


# 6. Create supervised ML dataset for predicting weights
lookback = 5  # number of days of historical FX returns as features
X_data, Y_weights = [], []


df_fx = df_returns[['EURUSD', 'GBPUSD', 'USDJPY']]


def compute_ols_weights(y, X):
   try:
       beta = np.linalg.lstsq(X, y, rcond=None)[0]
       return beta
   except:
       return [np.nan]*X.shape[1]


for t in range(lookback, len(df_returns)):
   fx_window = df_fx.iloc[t-lookback:t].values.flatten()
   X_data.append(fx_window)


   r_fx = df_returns[['EURUSD', 'GBPUSD', 'USDJPY']].iloc[t].values
   y_fix = df['Fixing_Mid'].iloc[t]
   y_prev = df['Fixing_Mid'].iloc[t-1]
   rhs = y_prev * (1 + r_fx)
   weights = compute_ols_weights(np.array([y_fix]), np.array([rhs]))
   Y_weights.append(weights)


X_ml = pd.DataFrame(X_data, index=df_returns.index[lookback:])
Y_ml = pd.DataFrame(Y_weights, columns=['w1', 'w2', 'w3'], index=df_returns.index[lookback:])


# 7. Split and train random forest
X_train, X_test, y_train, y_test = train_test_split(X_ml, Y_ml, test_size=0.2, shuffle=False)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)


# 8. Predict and evaluate
pred_weights = rf_model.predict(X_test)
pred_df = pd.DataFrame(pred_weights, columns=['w1', 'w2', 'w3'], index=y_test.index)


# 9. Plot predicted vs actual weights (one plot per weight)
for col in ['w1', 'w2', 'w3']:
   plt.figure(figsize=(12, 4))
   plt.plot(y_test.index, y_test[col], label=f"Actual {col}", linestyle='--')
   plt.plot(pred_df.index, pred_df[col], label=f"Predicted {col}")
   plt.title(f"Actual vs Predicted Weight: {col}")
   plt.xlabel("Date")
   plt.ylabel("Weight")
   plt.legend()
   plt.tight_layout()
   plt.show()


# 10. Optional: Compute RMSE
rmse = np.sqrt(mean_squared_error(y_test, pred_df))
print(f"RMSE (all weights): {rmse:.6f}")


# 11. Reconstruct predicted fixing values
reconstructed_fixing = []
actual_fixing = []
dates = y_test.index


for i, date in enumerate(dates):
   if i == 0:
       prev_fixing = df['Fixing_Mid'].loc[dates[i-1]] if i > 0 else df['Fixing_Mid'].loc[:date].iloc[-2]
   else:
       prev_fixing = actual_fixing[-1]


   fx_returns = df_returns.loc[date, ['EURUSD', 'GBPUSD', 'USDJPY']].values
   weights = pred_df.loc[date].values
   predicted_fixing = prev_fixing * (1 + np.dot(weights, fx_returns))
   reconstructed_fixing.append(predicted_fixing)
   actual_fixing.append(df['Fixing_Mid'].loc[date])


recon_df = pd.DataFrame({
   'Actual Fixing': actual_fixing,
   'Predicted Fixing': reconstructed_fixing
}, index=dates)


# 12. Plot predicted vs actual fixing
plt.figure(figsize=(12, 6))
plt.plot(recon_df.index, recon_df['Actual Fixing'], label='Actual Fixing')
plt.plot(recon_df.index, recon_df['Predicted Fixing'], label='Predicted Fixing', linestyle='--')
plt.title("Actual vs Predicted Fixing (USD/TND)")
plt.xlabel("Date")
plt.ylabel("Exchange Rate")
plt.legend()
plt.tight_layout()
plt.show()


# 13. Compute Fixing RMSE
fixing_rmse = mean_squared_error(recon_df['Actual Fixing'], recon_df['Predicted Fixing'], squared=False)
print(f"Fixing RMSE: {fixing_rmse:.6f}")