import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
data = yf.download(tickers, start='2018-01-01', end='2025-1-1', auto_adjust=True)
prices = data['Close']


# Compute log returns
log_returns = np.log(prices / prices.shift(1)).dropna()

# compute covariance matrix
cov_matrix = log_returns.cov()
corr_matrix = log_returns.corr()
# Compute portfolio variance, correlation, and volatility
portfolio_covariance = np.dot(weights.T, np.dot(cov_matrix, weights))
portfolio_correlation = corr_matrix
portfolio_volatility = np.sqrt(portfolio_covariance)
print(f"Portfolio Covariance: {portfolio_covariance:.4f}")
print(f"Portfolio Correlation Matrix:\n{portfolio_correlation}")
print(f"Portfolio Volatility: {portfolio_volatility:.4f}")

plt.figure(figsize=(8,6))
sns.heatmap(portfolio_correlation, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation Matrix of Returns")
plt.show()

# decompose covariance matrix using eigenvalues and eigenvectors
print("\nDecomposing Covariance Matrix:")
eigenvalues_cov, eigenvectors_cov = np.linalg.eigh(cov_matrix)
idx = np.argsort(eigenvalues_cov)[::-1]
eigenvalues_cov = eigenvalues_cov[idx]
eigenvectors_cov = eigenvectors_cov[:, idx]
eigenvalue_explanation = eigenvalues_cov / np.sum(eigenvalues_cov)
print(f"Explained Variance by Eigenvalues:\n{eigenvalue_explanation}")
pc1_cov = pd.Series(eigenvectors_cov[:,0], index=tickers)
pc2_cov = pd.Series(eigenvectors_cov[:,1], index=tickers)
pcs_cov = pd.DataFrame({'PC1': pc1_cov, 'PC2': pc2_cov})
print("PC1 and PC2 loadings:\n", pcs_cov)


#decompose correlation matrix using eigenvalues and eigenvectors
print("\nDecomposing Correlation Matrix:")
eigenvalues_corr, eigenvectors_corr = np.linalg.eigh(portfolio_correlation)
idx = np.argsort(eigenvalues_corr)[::-1]
eigenvalues_corr = eigenvalues_corr[idx]
eigenvectors_corr = eigenvectors_corr[:, idx]
eigenvalue_explanation = eigenvalues_corr / np.sum(eigenvalues_corr)
print(f"Explained Variance by Eigenvalues:\n{eigenvalue_explanation}")
pc1_corr = pd.Series(eigenvectors_corr[:,0], index=tickers)
pc2_corr = pd.Series(eigenvectors_corr[:,1], index=tickers)
pcs_corr = pd.DataFrame({'PC1': pc1_corr, 'PC2': pc2_corr})
print("PC1 and PC2 loadings:\n", pcs_corr)

# PC 1 contribution to portfolio variance
exposure_pc1 = np.dot(weights,pc1_cov)
contribution_pc1 = exposure_pc1**2 * eigenvalues_cov[0]

# PC 2 contribution to portfolio variance
exposure_pc2 = np.dot(weights,pc2_cov)
contribution_pc2 = exposure_pc2**2 * eigenvalues_cov[1]

print(f"\nPC1 Contribution to Portfolio Variance: {contribution_pc1:.4f}")
print(f"PC2 Contribution to Portfolio Variance: {contribution_pc2:.4f}")
