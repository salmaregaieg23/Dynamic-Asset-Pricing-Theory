# -*- coding: utf-8 -*-
"""
kalman_garch_gridsearch.py


This script:
1. Loads FX and basket data
2. Computes log-returns as features and target
3. Splits into 80/20 train/test
4. Fits an OLS on train to get residuals
5. Fits a GARCH(1,1) on those residuals to produce time-varying R_t
6. Performs a grid search over transition covariance Q (fixed R_t)
   using a manual Kalman filter update loop
7. Evaluates out-of-sample RMSE & MAPE for each Q
8. Selects best Q*, reruns manual filter with dynamic R_t
9. Plots forecast vs actual and time-varying weights
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from arch import arch_model
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error


# 1. Load and clean data
DATA_FILE = 'DAPTProject.xlsx'
if not os.path.exists(DATA_FILE):
   raise FileNotFoundError(f"Data file not found: {DATA_FILE}")
df = pd.read_excel(DATA_FILE, sheet_name='CurrenciesBaskets', parse_dates=['Date'], engine='openpyxl')
df = df.dropna(subset=['EUR','GBP','JPY','Fixing']).sort_values('Date')
df.set_index('Date', inplace=True)


# 2. Compute log-returns and target
df['dlogEUR'] = np.log(df['EUR']/df['EUR'].shift(1))
df['dlogGBP'] = np.log(df['GBP']/df['GBP'].shift(1))
df['dlogJPY'] = np.log(df['JPY']/df['JPY'].shift(1))
df['dlogFix'] = np.log(df['Fixing']/df['Fixing'].shift(1))
df.dropna(inplace=True)


# 3. Train/test split
split = int(len(df)*0.8)
train = df.iloc[:split].copy()
test  = df.iloc[split:].copy()


# 4. OLS baseline on train for residuals
features = ['dlogEUR','dlogGBP','dlogJPY']
X_train = train[features].values
y_train = train['dlogFix'].values
# add constant via np.linalg.lstsq intercept
coef_ols, *_ = np.linalg.lstsq(X_train, y_train, rcond=None)
resid_train = y_train - X_train.dot(coef_ols)


# 5. Fit GARCH(1,1) on train residuals
am = arch_model(resid_train, vol='Garch', p=1, q=1, dist='normal',rescale=False)
res_am = am.fit(disp='off')
# conditional variance for train
h_train = res_am.conditional_volatility**2
# forecast variance for test
forecasts = res_am.forecast(horizon=len(test), reindex=False)
h_test = forecasts.variance.values[-1]
# full R_t series
R_t = np.concatenate([h_train, h_test])


# full feature & target arrays
dlog_all = df['dlogFix'].values
X_all = df[features].values
T = len(df)
n = len(features)


# 6. Grid search on Q only (dynamic R_t)
grid_Q = [1e-7, 1e-6, 5e-6, 1e-5]
best = {'Q':None, 'mape':np.inf, 'rmse':None, 'states':None}


for Q in grid_Q:
   # manual Kalman filter with R_t
   state_means = np.zeros((T,n))
   P = 0.1 * np.eye(n)
   w = np.zeros(n)
   for t in range(T):
       # predict
       P_prior = P + Q*np.eye(n)
       w_prior = w
       # observation
       H = X_all[t].reshape(1,n)
       R = R_t[t]
       y = dlog_all[t]
       # update
       S = H.dot(P_prior).dot(H.T) + R
       K = P_prior.dot(H.T) / S
       innov = y - H.dot(w_prior)
       w = w_prior + (K.flatten()*innov)
       P = P_prior - K.dot(H).dot(P_prior)
       state_means[t] = w
   # anchored one-step forecast on test
   preds = []
   for i in range(len(test)):
       idx = split + i
       preds.append(np.dot(X_all[idx], state_means[idx]))
   df_eval = test.copy()
   df_eval.loc[:, 'pred_dlog'] = preds
   df_eval.loc[:, 'Fixing_pred'] = df_eval['Fixing'].shift(1)*np.exp(df_eval['pred_dlog'])
   df_eval.dropna(inplace=True)
   rmse = np.sqrt(mean_squared_error(df_eval['Fixing'], df_eval['Fixing_pred']))
   mape = mean_absolute_percentage_error(df_eval['Fixing'], df_eval['Fixing_pred'])*100
   print(f"Q={Q:.0e} -> RMSE={rmse:.6f}, MAPE={mape:.3f}%")
   if mape < best['mape']:
       best.update(Q=Q, mape=mape, rmse=rmse, states=state_means.copy())


print(f"\nBest Q={best['Q']:.0e}, RMSE={best['rmse']:.6f}, MAPE={best['mape']:.3f}%")


# 7. Use best states for weights
state_opt = best['states']
weights_opt = pd.DataFrame(state_opt, index=df.index, columns=[f'w_{f}' for f in features])


# 8. Plot forecast vs actual
preds = [np.dot(X_all[split+i], state_opt[split+i]) for i in range(len(test))]
df_plot = test.copy()
df_plot.loc[:, 'pred_dlog'] = preds
df_plot.loc[:, 'Fixing_pred'] = df_plot['Fixing'].shift(1)*np.exp(df_plot['pred_dlog'])
df_plot = df_plot.dropna()
plt.figure(figsize=(10,5))
plt.plot(df_plot.index, df_plot['Fixing'], label='Actual')
plt.plot(df_plot.index, df_plot['Fixing_pred'], label='Predicted', alpha=0.8)
plt.title('KF + GARCH Forecast')
plt.legend(); plt.tight_layout(); plt.show()


# 9. Plot weights
plt.figure(figsize=(12,5))
for col in weights_opt.columns:
   plt.plot(weights_opt.index, weights_opt[col], label=col)
plt.title('Time-Varying Weights with GARCH Noise')
plt.legend(); plt.tight_layout(); plt.show()


# 10. Show last weights
print("\nLast 5 weights:")
print(weights_opt.tail())