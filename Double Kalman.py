import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import matplotlib.pyplot as plt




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
df = df.dropna(subset=['EUR', 'GBP', 'JPY', 'Fixing', 'IBrate']).sort_values('Date')
df.set_index('Date', inplace=True)




# Compute log-returns and spread
df['dlogFix'] = np.log(df['Fixing'] / df['Fixing'].shift(1))
df['dlogEUR'] = np.log(df['EUR']    / df['EUR'].shift(1))
df['dlogGBP'] = np.log(df['GBP']    / df['GBP'].shift(1))
df['dlogJPY'] = np.log(df['JPY']    / df['JPY'].shift(1))
df['spread']  = df['IBrate'] - df['Fixing']
df.dropna(subset=['dlogFix', 'dlogEUR', 'dlogGBP', 'dlogJPY', 'spread'], inplace=True)




# Prepare arrays for the Kalman filter
T     = len(df)
X_fx  = df[['dlogEUR','dlogGBP','dlogJPY']].values
y_obs = df['dlogFix'].values
dim   = 4
split = int(0.8 * T)




# 2. Define Q and R grids to search
Q_vals = [1e-8, 1e-7, 1e-6, 1e-5]
R_vals = [1e-6, 1e-5, 1e-4, 1e-3]




best = {'Q': None, 'R': None, 'mape': np.inf}




# 3. Grid search with TRAIN-only filtering and PURE PREDICT on TEST
for q in Q_vals:
  for r in R_vals:
      Q = np.diag([q, q, q, q * 100])
      R = r




      theta = np.zeros(dim)
      P     = np.eye(dim) * 0.1




      # Training pass
      for t in range(split):
          theta_pred = theta.copy()
          P_pred     = P + Q




          H   = np.hstack([X_fx[t], 1.0]).reshape(1, dim)
          y_t = y_obs[t]




          S     = H.dot(P_pred).dot(H.T) + R
          K     = P_pred.dot(H.T) / S
          innov = y_t - H.dot(theta_pred)
          theta = theta_pred + (K.flatten() * innov)
          P     = P_pred - K.dot(H).dot(P_pred)




      # Testing pass (PURE PREDICT)
      theta_test   = theta.copy()
      P_test       = P.copy()
      preds        = np.zeros(T - split)
      spread_preds = np.zeros(T - split)




      for j, t in enumerate(range(split, T)):
          theta_prior = theta_test.copy()
          P_prior     = P_test + Q




          H = np.hstack([X_fx[t], 1.0]).reshape(1, dim)
          preds[j]        = H.dot(theta_prior).item()
          spread_preds[j] = theta_prior[3]




          theta_test = theta_prior
          P_test     = P_prior




      df_test = df.iloc[split:].copy()
      df_test['dlogFix_pred'] = pd.Series(preds, index=df_test.index)
      df_test['Fixing_pred'] = df_test['Fixing'].shift(1) * np.exp(df_test['dlogFix_pred'])
      df_test['s_pred']      = pd.Series(spread_preds, index=df_test.index)
      df_test['IBrate_pred'] = df_test['Fixing_pred'] + df_test['s_pred']
      df_test.dropna(subset=['Fixing_pred', 'IBrate_pred'], inplace=True)




      mape = mean_absolute_percentage_error(df_test['IBrate'], df_test['IBrate_pred']) * 100
      if mape < best['mape']:
          best.update(Q=q, R=r, mape=mape)




# 4. Report optimal hyperparameters
print(f"Optimal Q={best['Q']}, R={best['R']}, Test MAPE={best['mape']:.3f}%")




# 5. FINAL filtering + forecasting on the entire series
Q = np.diag([best['Q']]*3 + [best['Q']*100])
R = best['R']




theta = np.zeros(dim)
P     = np.eye(dim) * 0.1




dlogFix_pred_full = np.full(T, np.nan)
spread_pred_full  = np.full(T, np.nan)
theta_filt_full   = np.zeros((T, dim))




for t in range(T):
  theta_prior = theta.copy()
  P_prior     = P + Q




  H = np.hstack([X_fx[t], 1.0]).reshape(1, dim)
  dlogFix_pred_full[t] = H.dot(theta_prior).item()
  spread_pred_full[t]  = theta_prior[3]




  y_t = y_obs[t]
  S     = H.dot(P_prior).dot(H.T) + R
  K     = P_prior.dot(H.T) / S
  innov = y_t - H.dot(theta_prior)
  theta = theta_prior + (K.flatten() * innov)
  P     = P_prior - K.dot(H).dot(P_prior)




  theta_filt_full[t] = theta




# 6. Attach forecasts back to DataFrame
df['dlogFix_pred'] = dlogFix_pred_full
df['s_pred']       = spread_pred_full
df['Fixing_pred']  = df['Fixing'].shift(1) * np.exp(df['dlogFix_pred'])
df['IBrate_pred']  = df['Fixing_pred'] + df['s_pred']




# 7. Evaluate on the last 20%
test = df.iloc[split:].copy()
test.dropna(subset=['Fixing_pred', 'IBrate_pred'], inplace=True)




print("Final Evaluation on Test Set:")
print(f"  Fixing RMSE = {np.sqrt(mean_squared_error(test['Fixing'], test['Fixing_pred'])):.6f}")
print(f"  Fixing MAPE = {mean_absolute_percentage_error(test['Fixing'], test['Fixing_pred'])*100:.3f}%")
print(f"  IBrate RMSE = {np.sqrt(mean_squared_error(test['IBrate'], test['IBrate_pred'])):.6f}")
print(f"  IBrate MAPE = {mean_absolute_percentage_error(test['IBrate'], test['IBrate_pred'])*100:.3f}%")




# 8. Plots
plt.figure(figsize=(10, 4))
plt.plot(test.index, test['IBrate'],      label='Actual IBrate')
plt.plot(test.index, test['IBrate_pred'], label='Predicted IBrate', alpha=0.8)
plt.title('Interbank Rate: Actual vs Predicted')
plt.legend()
plt.tight_layout()
plt.show()




plt.figure(figsize=(12, 4))
plt.plot(df.index, theta_filt_full[:, 0], label='w_EUR')
plt.plot(df.index, theta_filt_full[:, 1], label='w_GBP')
plt.plot(df.index, theta_filt_full[:, 2], label='w_JPY')
plt.title('Time-Varying Weights (Filtered)')
plt.legend()
plt.tight_layout()
plt.show()




plt.figure(figsize=(12, 4))
plt.plot(df.index, df['spread'],        label='Actual spread')
plt.plot(df.index, df['s_pred'],        label='Predicted spread', alpha=0.8)
plt.title('Spread: Actual vs One-Step-Ahead Forecast')
plt.legend()
plt.tight_layout()
plt.show()


from scipy.stats import pearsonr


# --- Correlation Calculation ---
fix_corr, fix_corr_p = pearsonr(test['Fixing'], test['Fixing_pred'])
ib_corr, ib_corr_p   = pearsonr(test['IBrate'],  test['IBrate_pred'])


print(f"\nCorrelation (Fixing): {fix_corr:.4f} (p={fix_corr_p:.3g})")
print(f"Correlation (IBrate): {ib_corr:.4f} (p={ib_corr_p:.3g})")


# --- Directional Accuracy Calculation ---
# Compute direction for actual and predicted (diff sign)
fix_actual_diff = np.sign(test['Fixing'].diff())
fix_pred_diff   = np.sign(test['Fixing_pred'].diff())
ib_actual_diff  = np.sign(test['IBrate'].diff())
ib_pred_diff    = np.sign(test['IBrate_pred'].diff())


# Exclude first row after diff (will be nan)
fix_dir_acc = (fix_actual_diff[1:] == fix_pred_diff[1:]).mean() * 100
ib_dir_acc  = (ib_actual_diff[1:]  == ib_pred_diff[1:]).mean()  * 100


print(f"Directional Accuracy (Fixing): {fix_dir_acc:.2f}%")
print(f"Directional Accuracy (IBrate): {ib_dir_acc:.2f}%")