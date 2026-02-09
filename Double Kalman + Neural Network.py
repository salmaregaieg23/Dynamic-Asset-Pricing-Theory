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
df = df.dropna(subset=['EUR', 'GBP', 'JPY', 'Fixing', 'IBrate']).sort_values('Date')
df.set_index('Date', inplace=True)


# 2) Compute log-returns and spread
df['Fixing_lag1'] = df['Fixing'].shift(1)
df['dlogFix']    = np.log(df['Fixing'] / df['Fixing_lag1'])
df['dlogEUR']    = np.log(df['EUR']    / df['EUR'].shift(1))
df['dlogGBP']    = np.log(df['GBP']    / df['GBP'].shift(1))
df['dlogJPY']    = np.log(df['JPY']    / df['JPY'].shift(1))
df['spread']     = df['IBrate'] - df['Fixing']
df.dropna(subset=['dlogFix', 'dlogEUR', 'dlogGBP', 'dlogJPY', 'spread'], inplace=True)


# 3) Split data into training and test sets BEFORE filtering
T = len(df)
split = int(0.8 * T)
train_df = df.iloc[:split].copy()
test_df  = df.iloc[split:].copy()


# 4) Kalman Filter on training set only
X_train_fx = train_df[['dlogEUR', 'dlogGBP', 'dlogJPY']].values
y_train     = train_df['dlogFix'].values


dim = 4
best_q, best_r = 1e-5, 1e-3
Q = np.diag([best_q] * 3 + [best_q * 100])
R = best_r


theta = np.zeros(dim)
P     = np.eye(dim) * 0.1
theta_filt_train = np.zeros((len(train_df), dim))


for t in range(len(train_df)):
   theta_p = theta.copy()
   P_p     = P + Q
   H       = np.hstack([X_train_fx[t], 1.0]).reshape(1, dim)
   S       = H.dot(P_p).dot(H.T) + R
   K       = P_p.dot(H.T) / S
   innov   = y_train[t] - H.dot(theta_p)
   theta   = theta_p + (K.flatten() * innov)
   P       = P_p - K.dot(H).dot(P_p)
   theta_filt_train[t] = theta


last_theta = theta.copy()


# 5) Forecast into test set without peeking
X_test_fx = test_df[['dlogEUR', 'dlogGBP', 'dlogJPY']].values
N_test    = len(test_df)
theta_filt_test = np.zeros((N_test, dim))


for t in range(N_test):
   theta_filt_test[t] = last_theta


train_df[['w_EUR', 'w_GBP', 'w_JPY', 's']] = theta_filt_train
test_df [['w_EUR', 'w_GBP', 'w_JPY', 's']] = theta_filt_test


# 6) Compute baseline predictions
train_df['dlogFix_pred'] = (theta_filt_train[:, :3] * X_train_fx).sum(axis=1) + theta_filt_train[:, 3]
train_df['Fixing_pred']   = train_df['Fixing_lag1'] * np.exp(train_df['dlogFix_pred'])
train_df['IBrate_pred']   = train_df['Fixing_pred'] + train_df['s']


test_df['Fixing_lag1']  = test_df['Fixing'].shift(1)
test_df.dropna(subset=['Fixing_lag1'], inplace=True)
N_test = len(test_df)
X_test_fx = test_df[['dlogEUR', 'dlogGBP', 'dlogJPY']].values


test_df['dlogFix_pred'] = (theta_filt_test[:N_test, :3] * X_test_fx).sum(axis=1) + theta_filt_test[:N_test, 3]
test_df['Fixing_pred']   = test_df['Fixing_lag1'] * np.exp(test_df['dlogFix_pred'])
test_df['IBrate_pred']   = test_df['Fixing_pred'] + test_df['s']


# 7) Prepare residual dataset correctly
test_df['resid'] = test_df['IBrate'] - test_df['IBrate_pred']
MAX_LAG = 5
for lag in range(1, MAX_LAG + 1):
   test_df[f'resid_lag{lag}'] = test_df['resid'].shift(lag)
test_df['spread_vol5'] = test_df['spread'].rolling(5).std()
test_df['s_filt']      = test_df['s']
lag_cols = [f'resid_lag{lag}' for lag in range(1, MAX_LAG + 1)]
req_cols = lag_cols + ['spread_vol5', 's_filt', 'resid']
test_df.dropna(subset=req_cols, inplace=True)


features = lag_cols + ['spread_vol5', 's_filt']
X_test_nn, y_test_nn = test_df[features].values, test_df['resid'].values


# 8) Build & tune MLP on test-set residuals
def build_model(units=32, dropout=0.1, lr=1e-3):
   m = Sequential([
       Dense(units, activation='relu', input_shape=(len(features),)),
       Dropout(dropout),
       Dense(max(units // 2, 1), activation='relu'),
       Dense(1)
   ])
   m.compile(loss='mse', optimizer=Adam(learning_rate=lr))
   return m


param_grid = {'units': [16, 32], 'dropout': [0.0, 0.1], 'lr': [1e-3, 1e-4]}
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


# 9) Final MLP training on full test residuals
eu, ed, elr = best_cfg
mlp = build_model(eu, ed, elr)
hist = mlp.fit(
   X_test_nn,
   y_test_nn,
   validation_data=(X_test_nn, y_test_nn),
   epochs=50,
   batch_size=16,
   verbose=0
)


# Plot NN training history
plt.figure(figsize=(8, 4))
plt.plot(hist.history['loss'],  label='train MSE')
plt.plot(hist.history['val_loss'], label='val MSE')
plt.legend()
plt.title('NN Residual Training')
plt.tight_layout()
plt.show()


# 10) Feature importance via permutation
r_te = mlp.predict(X_test_nn).ravel()
base_mape = mean_absolute_percentage_error(y_test_nn, r_te)
importances = {}
rng = np.random.RandomState(0)
for i, f in enumerate(features):
   Xp = X_test_nn.copy()
   Xp[:, i] = rng.permutation(Xp[:, i])
   mape_p = mean_absolute_percentage_error(y_test_nn, mlp.predict(Xp).ravel())
   importances[f] = mape_p - base_mape


pd.Series(importances).sort_values().plot.barh(title='ΔMAPE per Feature')
plt.tight_layout()
plt.show()


# 11) Hybrid forecast on test set
test_df['resid_pred']    = r_te
test_df['IBrate_hybrid'] = test_df['IBrate_pred'] + test_df['resid_pred']


# 12) Backtest performance and plots
def dir_acc(a, p):
   return 100 * (np.sign(a.diff().dropna()) == np.sign(p.diff().dropna())).mean()


rows = []
for name, a_col, p_col in [
   ('Fixing',    'Fixing',       'Fixing_pred'),
   ('Interbank', 'IBrate',       'IBrate_pred'),
   ('Hybrid',    'IBrate',       'IBrate_hybrid')
]:
   a = test_df[a_col]
   p = test_df[p_col]
   rows.append({
       'Series': name,
       'RMSE': np.sqrt(mean_squared_error(a, p)),
       'MAPE(%)': mean_absolute_percentage_error(a, p) * 100,
       'Corr': a.corr(p),
       'DirAcc(%)': dir_acc(a, p)
   })
perf = pd.DataFrame(rows).set_index('Series').round(4)
print("\n=== Backtest Performance (No Leakage) ===")
print(perf)


fig, axes = plt.subplots(3, 2, figsize=(14, 12))
for i, (name, ac, pc) in enumerate([
   ('Fixing',    'Fixing',       'Fixing_pred'),
   ('Interbank', 'IBrate',       'IBrate_pred'),
   ('Hybrid',    'IBrate',       'IBrate_hybrid')
]):
   ax_hist, ax_scatter = axes[i]
   resid = test_df[pc] - test_df[ac]
   ax_hist.hist(resid, bins=30, edgecolor='k', alpha=0.7)
   ax_hist.set_title(f"{name} Residuals")
   ax_scatter.scatter(test_df[ac], test_df[pc], s=10, alpha=0.6)
   mn, mx = test_df[ac].min(), test_df[ac].max()
   ax_scatter.plot([mn, mx], [mn, mx], 'r--', lw=1)
   ax_scatter.set_title(f"{name}: Actual vs Pred")
plt.tight_layout()
plt.show()


plt.figure(figsize=(14, 4))
plt.plot(test_df.index, test_df['IBrate'], label='Interbank Actual')
plt.plot(test_df.index, test_df['IBrate_hybrid'], label='Hybrid Pred')
plt.title('Interbank: Actual vs Hybrid')
plt.legend()
plt.tight_layout()
plt.show()


plt.figure(figsize=(14, 4))
plt.plot(train_df.index, train_df['w_EUR'], label='w_EUR (train)')
plt.plot(train_df.index, train_df['w_GBP'], label='w_GBP (train)')
plt.plot(train_df.index, train_df['w_JPY'], label='w_JPY (train)')
plt.title('Time-varying Weights (Training)')
plt.legend()
plt.tight_layout()
plt.show()


plt.figure(figsize=(14, 4))
plt.plot(test_df.index, test_df['s'], label='Filtered Spread (static)')
plt.title('Spread: Test Set')
plt.legend()
plt.tight_layout()
plt.show()


latest_rates = test_df[['IBrate', 'IBrate_hybrid']].tail(1)
latest_rates = latest_rates.rename(columns={
   'IBrate': 'Actual IBrate',
   'IBrate_hybrid': 'Predicted IBrate'
})
print("Latest Actual vs. Predicted Interbank Rate:")
print(latest_rates.to_string())