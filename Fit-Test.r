#Model fitting testing*******************
# --- In-sample vs. Out-of-sample Diagnostics ---






# 1) Kalman-Filter Baseline Performance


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
