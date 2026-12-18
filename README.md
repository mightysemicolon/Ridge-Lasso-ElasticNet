# Ridge, Lasso and ElasticNet from scratch

Three regularized linear regression models written with NumPy only, trained with mini-batch gradient descent. I wrote them to understand what the penalty terms do in the update step, instead of calling scikit-learn.

Each model is in its own notebook and has the usual `fit` / `predict` interface.

## Models

All three minimize the mean squared error plus a penalty on the weights. The intercept is never penalized.

| Model | Penalty | Gradient of the penalty |
|---|---|---|
| Ridge | `l2 * sum(w^2)` | `2 * l2 * w` |
| Lasso | `l1 * sum(abs(w))` | `l1 * sign(w)` (subgradient) |
| ElasticNet | `alpha * l1_ratio * sum(abs(w)) + alpha/2 * (1 - l1_ratio) * sum(w^2)` | `alpha * l1_ratio * sign(w) + alpha * (1 - l1_ratio) * w` |

The ElasticNet parametrization (`alpha`, `l1_ratio`) follows the one in scikit-learn. Like scikit-learn, ElasticNet uses half of the mean squared error (`MSE / 2`), so its loss and gradient are on a different scale from Ridge and Lasso.

## Training

- Weights start from uniform random values in [-0.5, 0.5].
- In every epoch the data is shuffled and split into mini-batches.
- Training stops early when the change of the epoch loss is smaller than `tol`, or after `max_iter` epochs.
- The loss of each epoch is stored in `model.loss`.

## Test

Each notebook tests the model on synthetic data: 100 samples, 10 features, `y = X w + noise`. It plots the loss curve and true against predicted values.

Example:

```python
model = Ridge(learning_rate=0.01, max_iter=1000, tol=1e-4, batch_size=32, l2_regularization=0.01)
model.fit(X, y)
y_pred = model.predict(X)
```

## Files

- `Ridge Regression.ipynb`
- `Lasso Regression.ipynb`
- `ElasticNet Regression.ipynb`

## Requirements

numpy, matplotlib

## Authorship

All code in this repository was written by me, Mahan Keramati, without
the help of AI tools.
