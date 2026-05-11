import numpy as np
from sklearn.metrics import r2_score

class my_Regression:

    def __init__(self, ):
        pass

    def fit(self,X,y):
        self.n_features_in_ = X.shape[1]

        self.n_samples_fit_ = X.shape[0]

        idx = np.random.permutation(len(X))
        X = X[idx]
        y = y[idx]
        return X,y

    def predict(self,X):
        return

    def score(self, X, y):
        y_pred = self.predict(X)
        return r2_score(y, y_pred)

