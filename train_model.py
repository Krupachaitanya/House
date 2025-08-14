from sklearn.linear_model import LinearRegression
from sklearn.datasets import make_regression
import pickle

# Generate sample data
X, y = make_regression(n_samples=100, n_features=3, noise=0.1, random_state=42)

# Train a simple model
model = LinearRegression()
model.fit(X, y)

# Save the model
with open("house_price_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model trained and saved successfully!")