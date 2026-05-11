import numpy as np
from pandas import unique
import math

from sklearn.metrics import precision_score


class my_naive_bayes:
    pass

class my_BernoulliNB(my_naive_bayes):
    def __init__(self,alpha=1,binarize=None,prior=None):
        self.alpha = alpha
        self.binarize = binarize
        self.prior = prior

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)

        if self.binarize is None:
            self.binarize = np.mean(X,axis=0)
        X = (X>self.binarize).astype(float)

        self.n_feature_in_ = X.shape[1]
        self.classes_ = sorted(unique(y))
        self.class_count_ = len(self.classes_)

        self.py = np.zeros(shape=self.class_count_)
        self.pxy = np.zeros(shape=(self.class_count_,self.n_feature_in_))

        for i,uy in enumerate(self.classes_):
            X_y = X[y == uy]
            n_y = X_y.shape[0]
            if self.prior is None:
                self.py[i] = (n_y + self.alpha) / (len(y) + self.class_count_*self.alpha)
            else:
                self.py = self.prior

            for j in range(self.n_feature_in_):
                self.pxy[i,j] = (np.sum(X_y[:,j]) + self.alpha) / (n_y + 2 * self.alpha)
        self.nxy = 1-self.pxy

    def predict(self, X):
        result = []
        for x in X:
            p = np.ones(shape=(self.class_count_))
            for i in range(self.class_count_):
                p[i] *= self.py[i]
                for j in range(self.n_feature_in_):
                    if x[j]:
                        p[i] *= self.pxy[i,j]
                    else:
                        p[i] *= self.nxy[i,j]
            result.append(self.classes_[np.argmax(p)])
        return result

    def predict_proba(self, X):
        result = []

        for x in X:
            p = np.ones(shape=(self.class_count_))
            for i in range(self.class_count_):
                p[i] *= self.py[i]
                for j in range(self.n_feature_in_):
                    if x[j]:
                        p[i] *= self.pxy[i,j]
                    else:
                        p[i] *= self.nxy[i,j]
            result.append(p/np.sum(p))
        return result

class my_MultinomialNB(my_naive_bayes):
    def __init__(self,alpha=1,prior=None):
        self.alpha = alpha
        self.prior = prior

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)

        self.n_feature_in_ = X.shape[1]
        self.classes_ = sorted(unique(y))
        self.class_count_ = len(self.classes_)

        self.unique_X = []
        for i in range(self.n_feature_in_):
            x = sorted(unique(X[:,i]))
            self.unique_X.append(x)

        self.xy= [[] for _ in range(self.n_feature_in_)]
        self.py = []

        for uy in self.classes_:
            X_y = X[y == uy]
            n_y = X_y.shape[0]
            if self.prior is None:
                self.py.append((n_y + self.alpha) / (len(y) + self.class_count_*self.alpha))
            else:
                self.py = self.prior
            for j,M in enumerate(self.unique_X):
                pxy=[]
                for m in M:
                    pxy.append ((np.sum(X_y[:,j]==m) + self.alpha) / (n_y + len(M) * self.alpha))
                self.xy[j].append(pxy)


    def predict(self, X):
        result = []

        for x in X:
            p = np.ones(shape=(self.class_count_))
            for i in range(self.class_count_):
                p[i] *= self.py[i]
                for j,u_x in enumerate(self.unique_X):
                    for k,m in enumerate(u_x):
                        if x[j] == m:
                            p[i] *= self.xy[j][i][k]
            result.append(self.classes_[np.argmax(p)])
        return result

    def predict_proba(self, X):
        result = []

        for x in X:
            p = np.ones(shape=(self.class_count_))
            for i in range(self.class_count_):
                p[i] *= self.py[i]
                for j, u_x in enumerate(self.unique_X):
                    for k, m in enumerate(u_x):
                        if x[j] == m:
                            p[i] *= self.xy[j][i][k]
            result.append(p/np.sum(p))
        return result

    def score(self, X, y):
        y_pred = self.predict(X)
        return precision_score(y, y_pred,average='macro')

class my_GaussianNB(my_naive_bayes):
    def __init__(self,priors=None):
        self.priors = priors

    def gauss(self,x,mu,sigma):
        coef = 1.0 / (math.sqrt(2 * math.pi) * sigma)
        exp_part = math.exp(-(x - mu)**2 / (2 * sigma**2))
        return coef*exp_part

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)

        self.n_feature_in_ = X.shape[1]
        self.classes_ = sorted(unique(y))
        self.class_count_ = len(self.classes_)
        self.py = []

        self.pxy = np.zeros(shape=(self.class_count_,self.n_feature_in_,2))

        for i,uy in enumerate(self.classes_):
            X_y = X[y == uy]
            n_y = X_y.shape[0]
            if self.priors is None:
                self.py.append((n_y) / (len(y) + self.class_count_))
            else:
                self.py=self.priors
            for j in range(self.n_feature_in_):
                self.pxy[i][j] = np.mean(X_y[:,j]),np.std(X_y[:,j])

    def predict(self, X):
        result = []

        for x in X:
            p = np.ones(shape=(self.class_count_))
            for i in range(self.class_count_):
                p[i] *= self.py[i]
                for j in range(self.n_feature_in_):
                    p[i] *= self.gauss(x[j],self.pxy[i][j][0],self.pxy[i][j][1])
            result.append(self.classes_[np.argmax(p)])
        return result

    def predict_proba(self, X):
        result = []

        for x in X:
            p = np.ones(shape=(self.class_count_))
            for i in range(self.class_count_):
                p[i] *= self.py[i]
                for j in range(self.n_feature_in_):
                    p[i] *= self.gauss(x[j], self.pxy[i][j][0], self.pxy[i][j][1])
            result.append(p/np.sum(p))
        return result

    def score(self, X, y):
        y_pred = self.predict(X)
        return precision_score(y, y_pred,average='macro')


if __name__ == '__main__':

    X = [[1,0,3],[1,0,3],[1,0,2],[1,0,2],
         [1,0,3],[1,0,3],[1,0,2],[1,0,2],
         [0,1,3],[0,1,3],[0,1,2],[0,1,2],
         [0,1,1],[0,1,1],[0,1,1],[0,1,1],
         [0,0,0],[0,0,0],[1,1,0],[1,1,0]]
    y = [1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,1,0,1]

    my_BNB = my_MultinomialNB()
    my_BNB.fit(X,y)
    X_test = [[0,0,0],[0,0,1],[0,0,2],[0,0,3]]
    pred_y = my_BNB.predict(X_test)
    pred_prob = my_BNB.predict_proba(X_test)
    print(pred_y)
    print(pred_prob)
    print('------------------------------------')
    from sklearn.naive_bayes import MultinomialNB
    my_BNB = MultinomialNB()
    my_BNB.fit(X,y)
    pred_y = my_BNB.predict(X_test)
    pred_y_pro = my_BNB.predict_proba(X_test)
    print(pred_y)
    print(pred_y_pro)



    # from sklearn.datasets import load_iris
    # iris = load_iris()
    # X = iris.data
    # y = iris.target
    # from sklearn.model_selection import train_test_split
    # from sklearn.naive_bayes import GaussianNB
    # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # my_BNB = GaussianNB()
    # my_BNB.fit(X_train,y_train)
    # pred_y = my_BNB.predict(X_test[:5])
    # pred_y_pro = my_BNB.predict_proba(X_test[:5])
    # print(pred_y)
    # print(pred_y_pro)
    #
    # print('---------------------------')
    # my_BNB = my_GaussianNB()
    # my_BNB.fit(X,y)
    # my_BNB.fit(X_train, y_train)
    # pred_y = my_BNB.predict(X_test[:5])
    # pred_y_pro = my_BNB.predict_proba(X_test[:5])
    # print(pred_y)
    # print(pred_y_pro)

    # X = np.random.randint(5,size=(6,100))
    # y = np.array([1, 2, 3, 4, 4, 5])
    # from sklearn.naive_bayes import MultinomialNB
    # clf = my_MultinomialNB()
    # clf.fit(X, y)
    # print(clf.predict(X))

    pass

