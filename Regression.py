
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score


# 1. Load & preprocess data
DATA_FILE = 'DAPTProject.xlsx'
if not os.path.exists(DATA_FILE):
   raise FileNotFoundError(f"Data file not found: {DATA_FILE}")


df = pd.read_excel(
   DATA_FILE,
   sheet_name='CurrenciesBaskets',
   parse_dates=['Date'],
   engine='openpyxl'
)
df.dropna(subset=['EUR','GBP','JPY','Fixing'], inplace=True)
df.sort_values('Date', inplace=True)
df.set_index('Date', inplace=True)


# 2. Compute daily log-returns
for col in ['EUR','GBP','JPY']:
   df[f'dlog_{col}'] = np.log(df[col] / df[col].shift(1))
df['dlog_Fix'] = np.log(df['Fixing'] / df['Fixing'].shift(1))


# 3. Create lagged FX returns so model only sees t-1 info when predicting t
df['lag_dlog_EUR'] = df['dlog_EUR'].shift(1)
df['lag_dlog_GBP'] = df['dlog_GBP'].shift(1)
df['lag_dlog_JPY'] = df['dlog_JPY'].shift(1)


# 4. Drop rows with NaNs after shifting
df.dropna(subset=['lag_dlog_EUR','lag_dlog_GBP','lag_dlog_JPY','dlog_Fix'], inplace=True)


# 5. Train/test split (80/20)
split_idx = int(len(df) * 0.8)
train = df.iloc[:split_idx].copy()
test  = df.iloc[split_idx:].copy()


# 6. Prepare feature matrix (lagged returns) and target (today’s interbank log-return)
feature_cols = ['lag_dlog_EUR','lag_dlog_GBP','lag_dlog_JPY']
X_train = train[feature_cols].values
y_train = train['dlog_Fix'].values
X_test  = test[feature_cols].values


# 7. Fit OLS (no intercept)
lr = LinearRegression(fit_intercept=False)
lr.fit(X_train, y_train)
weights = lr.coef_
print("Estimated constant weights (EUR, GBP, JPY):", weights)


# 8. Out-of-sample forecast of dlogFix on test set
pred_dlog = lr.predict(X_test)


#    Build level forecast by anchoring to previous day's actual Fixing
test = test.copy()
test['pred_dlog']    = pred_dlog
test['Fixing_pred'] = test['Fixing'].shift(1) * np.exp(test['pred_dlog'])
test.dropna(subset=['Fixing_pred'], inplace=True)


# 9. Evaluate: RMSE, MAPE, and now R^2
rmse = np.sqrt(mean_squared_error(test['Fixing'], test['Fixing_pred']))
mape = mean_absolute_percentage_error(test['Fixing'], test['Fixing_pred']) * 100
r2   = r2_score(test['Fixing'], test['Fixing_pred'])


print(f"Out-of-Sample RMSE: {rmse:.6f}")
print(f"Out-of-Sample MAPE: {mape:.3f} %")
print(f"Out-of-Sample R²: {r2:.4f}")


# 10. Plot Actual vs. Predicted
plt.figure(figsize=(10,5))
plt.plot(test.index, test['Fixing'],      label='Actual')
plt.plot(test.index, test['Fixing_pred'], label='Predicted', alpha=0.8)
plt.title('Constant-Weight OLS Forecast (lagged FX returns)')
plt.legend()
plt.tight_layout()
plt.show()
