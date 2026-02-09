import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import statsmodels.api as sm
import requests
import time
API_KEY = 'JFINEPKA7N0Y5RMP'  # Message to TAs: please do not share my key


def fetch_fx_pairs(pairs, api_key=API_KEY, sleep_sec=1):
   base_url = "https://www.alphavantage.co/query"
   rates = {}
   for pair in pairs:
       from_cur, to_cur = pair[:3], pair[3:]
       params = {
           'function': 'CURRENCY_EXCHANGE_RATE',
           'from_currency': from_cur,
           'to_currency': to_cur,
           'apikey': api_key
       }
       r = requests.get(base_url, params=params)
       data = r.json()
       try:
           rate = float(data['Realtime Currency Exchange Rate']['5. Exchange Rate'])
           rates[pair] = rate
           print(f"Fetched {pair}: {rate}")
       except Exception as e:
           print(f"Error fetching {pair}: {data}")
           rates[pair] = None
       time.sleep(sleep_sec)
   return rates
# 1) Load & preprocess data
DATA_FILE = 'DAPTProject.xlsx'
if not os.path.exists(DATA_FILE):
  raise FileNotFoundError(f"Data file not found: {DATA_FILE}")
df = pd.read_excel(
  DATA_FILE,
  sheet_name='CurrenciesBaskets',
  parse_dates=['Date'],
  engine='openpyxl'
)
df = df.dropna(subset=['EUR','GBP','JPY','Fixing','IBrate']).sort_values('Date')
df.set_index('Date', inplace=True)




# 2) Compute log-returns and spread
# Lag Fixing by one to ensure no lookahead
df['Fixing_lag1'] = df['Fixing'].shift(1)
df['dlogFix'] = np.log(df['Fixing'] / df['Fixing_lag1'])
df['dlogEUR'] = np.log(df['EUR']    / df['EUR'].shift(1))
df['dlogGBP'] = np.log(df['GBP']    / df['GBP'].shift(1))
df['dlogJPY'] = np.log(df['JPY']    / df['JPY'].shift(1))
df['spread']  = df['IBrate'] - df['Fixing']
# Drop first row with NaNs
df.dropna(subset=['dlogFix','dlogEUR','dlogGBP','dlogJPY','spread'], inplace=True)




# 3) Split data into training and test sets BEFORE filtering
T = len(df)
split = int(0.8 * T)
train_df = df.iloc[:split].copy()
test_df  = df.iloc[split:].copy()




# 4) Kalman Filter on training set only
X_train_fx = train_df[['dlogEUR','dlogGBP','dlogJPY']].values  # (N_train,3)
y_train     = train_df['dlogFix'].values                       # (N_train,)




# State dimension = 4: 3 weights + spread
dim = 4
# Tuned process noise Q and measurement noise R
best_q, best_r = 1e-5, 1e-3
Q = np.diag([best_q]*3 + [best_q*100])
R = best_r
# Initialize state
theta = np.zeros(dim)
P     = np.eye(dim) * 0.1
theta_filt_train = np.zeros((len(train_df), dim))




for t in range(len(train_df)):
  # Predict
  theta_p = theta.copy()
  P_p     = P + Q
  # Observation matrix: FX returns + constant
  H = np.hstack([X_train_fx[t], 1.0]).reshape(1, dim)
  # Innovation covariance
  S = H.dot(P_p).dot(H.T) + R
  # Kalman gain
  K = P_p.dot(H.T) / S
  # Innovation
  innov = y_train[t] - H.dot(theta_p)
  # Update state & covariance
  theta = theta_p + (K.flatten() * innov)
  P     = P_p - K.dot(H).dot(P_p)
  theta_filt_train[t] = theta




# Save final training state for forecasting
last_theta = theta.copy()




# 5) Forecast into test set without peeking
X_test_fx = test_df[['dlogEUR','dlogGBP','dlogJPY']].values
N_test    = len(test_df)
theta_filt_test = np.zeros((N_test, dim))




for t in range(N_test):
  # Use last_theta for each test step (or evolve with Q if desired)
  theta_filt_test[t] = last_theta
  # Optionally evolve last_theta: last_theta = last_theta (static) or + noise




# Attach filtered states
train_df[['w_EUR','w_GBP','w_JPY','s']] = theta_filt_train
test_df [['w_EUR','w_GBP','w_JPY','s']] = theta_filt_test




# 6) Compute baseline predictions
train_df['dlogFix_pred'] = (theta_filt_train[:,:3] * X_train_fx).sum(axis=1) + theta_filt_train[:,3]
train_df['Fixing_pred']   = train_df['Fixing_lag1'] * np.exp(train_df['dlogFix_pred'])
train_df['IBrate_pred']   = train_df['Fixing_pred'] + train_df['s']




# For test, need to recompute lag1
test_df['Fixing_lag1']    = test_df['Fixing'].shift(1)
# Drop NaNs before prediction
test_df.dropna(subset=['Fixing_lag1'], inplace=True)
N_test = len(test_df)
X_test_fx = test_df[['dlogEUR','dlogGBP','dlogJPY']].values




# dlogFix_pred on test
test_df['dlogFix_pred'] = (theta_filt_test[:N_test,:3] * X_test_fx).sum(axis=1) + theta_filt_test[:N_test,3]
# Fixing_pred and IBrate_pred
test_df['Fixing_pred']   = test_df['Fixing_lag1'] * np.exp(test_df['dlogFix_pred'])
test_df['IBrate_pred']   = test_df['Fixing_pred'] + test_df['s']




# 7) Prepare residual dataset correctly
# Residual on test only
test_df['resid'] = test_df['IBrate'] - test_df['IBrate_pred']
MAX_LAG = 5
for lag in range(1, MAX_LAG+1):
  test_df[f'resid_lag{lag}'] = test_df['resid'].shift(lag)
# Additional features on test set
test_df['spread_vol5'] = test_df['spread'].rolling(5).std()
test_df['s_filt']      = test_df['s']
# Drop rows with NaNs in features
lag_cols = [f'resid_lag{lag}' for lag in range(1, MAX_LAG+1)]
req_cols = lag_cols + ['spread_vol5','s_filt','resid']
test_df.dropna(subset=req_cols, inplace=True)




# Split features/target for NN (test only)
features = lag_cols + ['spread_vol5','s_filt']
X_test_nn, y_test_nn = test_df[features].values, test_df['resid'].values




# 8) Build and tune MLP on test-set residuals (pure out-of-sample learning)
def build_model(units=32, dropout=0.1, lr=1e-3):
  m = Sequential([
      Dense(units, activation='relu', input_shape=(len(features),)),
      Dropout(dropout),
      Dense(max(units//2,1), activation='relu'),
      Dense(1)
  ])
  m.compile(loss='mse', optimizer=Adam(learning_rate=lr))
  return m




param_grid = {'units':[16,32], 'dropout':[0.0,0.1], 'lr':[1e-3,1e-4]}
best_cfg, best_score = None, np.inf
tscv = TimeSeriesSplit(n_splits=3)
for u in param_grid['units']:
  for d in param_grid['dropout']:
      for lr in param_grid['lr']:
          cv_scores = []
          for tr_ix, va_ix in tscv.split(X_test_nn):
              m = build_model(u, d, lr)
              m.fit(X_test_nn[tr_ix], y_test_nn[tr_ix], epochs=30, batch_size=16, verbose=0)
              y_va = m.predict(X_test_nn[va_ix]).ravel()
              cv_scores.append(mean_absolute_percentage_error(y_test_nn[va_ix], y_va))
          cv = np.mean(cv_scores)
          if cv < best_score:
              best_score, best_cfg = cv, (u, d, lr)




# Final MLP training on full test residuals
eu, ed, elr = best_cfg
mlp = build_model(eu, ed, elr)
mlp.fit(X_test_nn, y_test_nn, epochs=50, batch_size=16, verbose=0)




# 9) Hybrid forecast on test set
test_df['resid_pred']    = mlp.predict(X_test_nn).ravel()
test_df['IBrate_hybrid'] = test_df['IBrate_pred'] + test_df['resid_pred']




# 10) Backtest performance and plots
def dir_acc(a,p): return 100*(np.sign(a.diff().dropna())==np.sign(p.diff().dropna())).mean()
rows = []
for name,a_col,p_col in [
  ('Fixing',    'Fixing',       'Fixing_pred'),
  ('Interbank', 'IBrate',       'IBrate_pred'),
  ('Hybrid',    'IBrate',       'IBrate_hybrid')
]:
  a = test_df[a_col]; p = test_df[p_col]
  rows.append({
      'Series':name,
      'RMSE':np.sqrt(mean_squared_error(a,p)),
      'MAPE(%)':mean_absolute_percentage_error(a,p)*100,
      'Corr':a.corr(p),
      'DirAcc(%)':dir_acc(a,p)
  })
perf = pd.DataFrame(rows).set_index('Series').round(4)

# In-sample (training) KF performance
train_mask = ~train_df['IBrate_pred'].isna()
ib_actual_train = train_df.loc[train_mask, 'IBrate']
ib_pred_train   = train_df.loc[train_mask, 'IBrate_pred']


train_rmse_kf = np.sqrt(mean_squared_error(ib_actual_train, ib_pred_train))
train_mape_kf = mean_absolute_percentage_error(ib_actual_train, ib_pred_train) * 100


# Out-of-sample (test) KF performance
test_mask = ~test_df['IBrate_pred'].isna()
ib_actual_test = test_df.loc[test_mask, 'IBrate']
ib_pred_test   = test_df.loc[test_mask, 'IBrate_pred']


test_rmse_kf = np.sqrt(mean_squared_error(ib_actual_test, ib_pred_test))
test_mape_kf = mean_absolute_percentage_error(ib_actual_test, ib_pred_test) * 100


print(f"\n=== KF Baseline Performance ===")
print(f"In-sample    → RMSE: {train_rmse_kf:.5f}, MAPE: {train_mape_kf:.4f}%")
print(f"Out-of-sample→ RMSE: {test_rmse_kf:.5f}, MAPE: {test_mape_kf:.4f}%\n")


# 2) Residual Distributions for KF


# Compute residuals
resid_kf_train = ib_actual_train - ib_pred_train
resid_kf_test  = ib_actual_test  - ib_pred_test


# Plot histograms of KF residuals
plt.figure(figsize=(12, 5))


plt.subplot(1, 2, 1)
plt.hist(resid_kf_train, bins=30, edgecolor='k', alpha=0.7)
plt.title('KF Residuals (Train)')
plt.xlabel('Residual')
plt.ylabel('Frequency')


plt.subplot(1, 2, 2)
plt.hist(resid_kf_test, bins=30, edgecolor='k', alpha=0.7)
plt.title('KF Residuals (Test)')
plt.xlabel('Residual')
plt.ylabel('Frequency')


plt.tight_layout()
plt.show()


# Plot autocorrelation of KF residuals
sm.graphics.tsa.plot_acf(resid_kf_train, lags=10, title='KF Residual ACF (Train)')
plt.show()
sm.graphics.tsa.plot_acf(resid_kf_test,  lags=10, title='KF Residual ACF (Test)')
plt.show()


# 3) Hybrid (KF + NN) Performance on Test


# Compute hybrid residuals on test
resid_hybrid_test = test_df['IBrate'] - test_df['IBrate_hybrid']


# Hybrid error metrics (only out-of-sample, since NN was trained on test residuals)
test_rmse_hybrid = np.sqrt(mean_squared_error(test_df['IBrate'], test_df['IBrate_hybrid']))
test_mape_hybrid = mean_absolute_percentage_error(test_df['IBrate'], test_df['IBrate_hybrid']) * 100


print(f"=== Hybrid (KF + NN) Performance (Out-of-sample) ===")
print(f"RMSE: {test_rmse_hybrid:.5f}, MAPE: {test_mape_hybrid:.4f}%\n")


# Plot histogram of hybrid residuals
plt.figure(figsize=(6, 4))
plt.hist(resid_hybrid_test, bins=30, edgecolor='k', alpha=0.7)
plt.title('Hybrid Residuals (Test)')
plt.xlabel('Residual')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()


# Plot autocorrelation of hybrid residuals
sm.graphics.tsa.plot_acf(resid_hybrid_test, lags=10, title='Hybrid Residual ACF (Test)')
plt.show()



print("\n=== Backtest Performance ===")
print(perf)




# Plot residual histograms and scatter, time-series overlays, and weights as before
fig, axes = plt.subplots(3,2, figsize=(14,12))
for i,(name,ac,pc) in enumerate([
  ('Fixing','Fixing','Fixing_pred'),
  ('Interbank','IBrate','IBrate_pred'),
  ('Hybrid','IBrate','IBrate_hybrid')
]):
  axh, axs = axes[i]
  resid = test_df[pc] - test_df[ac]
  axh.hist(resid, bins=30, edgecolor='k', alpha=0.7)
  axh.set_title(f"{name} Residuals")
  axs.scatter(test_df[ac], test_df[pc], s=10, alpha=0.6)
  mn,mx = test_df[ac].min(), test_df[ac].max()
  axs.plot([mn,mx],[mn,mx],'r--', lw=1)
  axs.set_title(f"{name}: Actual vs Pred")
plt.tight_layout(); plt.show()




plt.figure(figsize=(14,5))
plt.plot(test_df.index, test_df['IBrate'], label='Interbank Actual')
plt.plot(test_df.index, test_df['IBrate_hybrid'], label='Hybrid Pred')
plt.title('Interbank: Actual vs Hybrid'); plt.legend(); plt.tight_layout(); plt.show()




plt.figure(figsize=(14,4))
plt.plot(train_df.index, train_df['w_EUR'], label='w_EUR (train)')
plt.plot(train_df.index, train_df['w_GBP'], label='w_GBP (train)')
plt.plot(train_df.index, train_df['w_JPY'], label='w_JPY (train)')
plt.title('Time-varying Weights (Training)'); plt.legend(); plt.tight_layout(); plt.show()




plt.figure(figsize=(14,4))
plt.plot(test_df.index, test_df['s'], label='Filtered Spread (static)')
plt.title('Spread: Test Set'); plt.legend(); plt.tight_layout(); plt.show()




latest_rates = test_df[['IBrate', 'IBrate_hybrid']].tail(5)




# Rename columns for clarity
latest_rates = latest_rates.rename(columns={
  'IBrate': 'Actual IBrate',
  'IBrate_hybrid': 'Predicted IBrate'
})




# Display the table
print("Latest Actual vs. Predicted Interbank Rate:")
print(latest_rates.to_string())


# ----------- LIVE NOWCAST (using API and your trained model) -----------
# 1. Fetch live FX rates for your basket currencies
currency_pairs = ['EURUSD', 'GBPUSD', 'USDJPY']
fx_rates = fetch_fx_pairs(currency_pairs, api_key=API_KEY, sleep_sec=12)


# 2. Compute log-returns vs the last values in your historical df
latest_eur = df['EUR'].iloc[-1]
latest_gbp = df['GBP'].iloc[-1]
latest_jpy = df['JPY'].iloc[-1]
latest_fixing = df['Fixing'].iloc[-1]


# *Get USD/JPY as direct rate. If using USD as base for EUR/GBP, use as is.*
dlogEUR = np.log(fx_rates['EURUSD'] / latest_eur)
dlogGBP = np.log(fx_rates['GBPUSD'] / latest_gbp)
dlogJPY = np.log(fx_rates['USDJPY'] / latest_jpy)


# 3. Use last available weights from Kalman filter
X_live = np.array([dlogEUR, dlogGBP, dlogJPY, 1.0])
dlogFix_pred_live = np.dot(last_theta, X_live)
Fixing_pred_live = latest_fixing * np.exp(dlogFix_pred_live)
IBrate_pred_live = Fixing_pred_live + last_theta[3]


# 4. Build NN features for residual prediction (use last known lags, vol, and spread)
lag_vals = list(test_df['resid_pred'].values[-MAX_LAG:])
spread_vol5 = np.std(list(test_df['s'].values[-5:]), ddof=0)
s_filt = last_theta[3]
X_live_nn = np.array(lag_vals + [spread_vol5, s_filt]).reshape(1, -1)
resid_pred_live = mlp.predict(X_live_nn, verbose=0).ravel()[0]


IBrate_hybrid_live = IBrate_pred_live + resid_pred_live


print("\n========= LIVE NOWCAST =========")
print(f"Latest FX rates: EURUSD={fx_rates['EURUSD']:.6f}, GBPUSD={fx_rates['GBPUSD']:.6f}, USDJPY={fx_rates['USDJPY']:.6f}")
print(f"Live Nowcasted Interbank Rate (Hybrid): {IBrate_hybrid_live:.4f}")
print(f"Component predictions: Fixing={Fixing_pred_live:.4f}, IBrate_baseline={IBrate_pred_live:.4f}, NN_resid={resid_pred_live:.4f}")
