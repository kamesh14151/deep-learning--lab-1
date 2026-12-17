from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error

# Generate noisy sine data
rng = np.random.RandomState(42)
X_all = np.sort(rng.uniform(0, 2 * np.pi, 60))[:, np.newaxis]
y_all = np.sin(X_all).ravel() + rng.normal(0, 0.25, 60)

X_tr, X_va, y_tr, y_va = train_test_split(X_all, y_all, test_size=0.33, random_state=42)

for deg in:
    poly = PolynomialFeatures(degree=deg)
    X_tr_p = poly.fit_transform(X_tr)
    X_va_p = poly.transform(X_va)
    
    model = LinearRegression().fit(X_tr_p, y_tr)
    tr_err = mean_squared_error(y_tr, model.predict(X_tr_p))
    va_err = mean_squared_error(y_va, model.predict(X_va_p))
    print(f"Degree {deg:2d} (No Reg) -> Train MSE: {tr_err:.4f}, Val MSE: {va_err:.4f}")

# Apply L2 Regularisation (Ridge) to Degree 15
poly15 = PolynomialFeatures(degree=15)
scaler15 = StandardScaler() # Scale polynomial features before Ridge
X_tr_15 = scaler15.fit_transform(poly15.fit_transform(X_tr))
X_va_15 = scaler15.transform(poly15.transform(X_va))

ridge = Ridge(alpha=1.0).fit(X_tr_15, y_tr)
print(f"Degree 15 (L2 Reg) -> Train MSE: {mean_squared_error(y_tr, ridge.predict(X_tr_15)):.4f}, "
      f"Val MSE: {mean_squared_error(y_va, ridge.predict(X_va_15)):.4f}")
