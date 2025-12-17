import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Part 2: Implementation of AdaBoost with decision trees as weak learners

class AdaBoost:
    def __init__(self, n_estimators=60, max_depth=10):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.betas = []
        self.models = []

    def fit(self, X, y):
        # Convert labels from {0,1} to {-1,1}
        y_ = np.where(y == 0, -1, 1)

        n = X.shape[0]

        # Initialize sample weights
        w = np.ones(n) / n

        for _ in range(self.n_estimators):
            # Train weak learner
            clf = DecisionTreeClassifier(
                max_depth=self.max_depth,
                random_state=0
            )
            clf.fit(X, y_, sample_weight=w)

            # Predict on training data
            pred = clf.predict(X)

            # Compute weighted error
            err = np.sum(w * (pred != y_))

            # Stop if weak learner is no better than random
            if err >= 0.5:
                break

            # Numerical stability
            err = max(err, 1e-10)

            # Compute beta (alpha)
            beta = 0.5 * np.log((1 - err) / err)

            # Update sample weights
            w *= np.exp(-beta * y_ * pred)
            w /= np.sum(w)

            # Store model and weight
            self.models.append(clf)
            self.betas.append(beta)

        return self

    def predict(self, X):
        # Weighted sum of predictions
        agg = np.zeros(X.shape[0])

        for beta, clf in zip(self.betas, self.models):
            agg += beta * clf.predict(X)

        # Convert from {-1,1} to {0,1}
        preds = np.where(agg >= 0, 1, 0)
        return preds

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))
