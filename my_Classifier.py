import numpy as np
from sklearn.metrics import precision_score

class my_Classifier:

    def __init__(self,):
        pass

    def fit(self,X,y):

        self.classes_ = np.unique(y)

        self.n_classes_ =  len(self.classes_)

        self.n_features_in_ = X.shape[1]

        self.n_samples_fit_ = X.shape[0]

        idx = np.random.permutation(len(X))
        X = X[idx]
        y = y[idx]
        return X,y

    def predict(self,X):
        return

    def predict_proba(self,X):
        return

    def score(self, X, y):
        y_pred = self.predict(X)
        return precision_score(y, y_pred, average='macro')

