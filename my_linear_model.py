import random
import numpy as np
from my_Regression import my_Regression
from my_Classifier import my_Classifier
from sklearn.metrics import precision_score

class linear_model_Regression(my_Regression):

    def __init__(self, fit_intercept=True):
        super().__init__()
        self.fit_intercept = fit_intercept
        self.theta = None

    def fit(self, X, y):
        super().fit(X,y)
        X = np.array(X)
        y = np.array(y)
        if self.fit_intercept:
            X = np.column_stack((np.ones(X.shape[0]), X))
        return X,y

    def predict(self, X_test):
        if self.fit_intercept:
            return X_test @ self.coef_ + self.intercept_
        else:
            return X_test @ self.coef_

    @property
    def theta_(self):
        return self.theta

    @property
    def coef_(self):
        return self.theta[1:] if self.fit_intercept else self.theta

    @property
    def intercept_(self):
        return self.theta[0] if self.fit_intercept else 0.0

class my_LinearRegression(linear_model_Regression):
    def __init__(self, fit_intercept=True):
        super().__init__(fit_intercept)

    def fit(self, X, y):
        X,y = super().fit(X, y)
        self.theta = np.linalg.lstsq(X, y, rcond=None)[0]
        return self

class my_Lasso(linear_model_Regression):
    def __init__(self,alpha=1.0, fit_intercept=True,max_iter=1000,tol=1e-4):
        super().__init__(fit_intercept)
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol

    def soft_threshold(self,rho):
        if rho < -self.alpha:
            return rho+self.alpha
        elif rho > self.alpha:
            return rho-self.alpha
        else:
            return 0.0

    def lasso_coordinate_descent(self,X,y):
        m, n = X.shape
        w = np.zeros(n)
        X_col_norms=np.sum(X**2,axis=0) / m

        for _ in range(self.max_iter):
            w_old = w.copy()

            for j in range(n):
                y_pred = X @ w
                r = y- y_pred + X[:,j] * w[j]

                rho_j = np.dot(X[:,j],r) / m

                w[j] = self.soft_threshold(rho_j) / X_col_norms[j]
            if np.linalg.norm(w - w_old,ord=1) < self.tol:
                break
        return w

    def fit(self, X, y):
        X,y = super().fit(X, y)
        self.theta = self.lasso_coordinate_descent(X,y)

class my_Ridge(linear_model_Regression):
    def __init__(self, alpha=1.0 , fit_intercept=True,standardize=True,solver='svd',max_iter=1000,tol=1e-4):
        super().__init__(fit_intercept)
        self.alpha = alpha
        self.standardize = standardize
        self.max_iter = max_iter
        self.tol = tol
        self.solver = solver

    def _standardize(self,X,y):
        Xc = X.copy()
        yc = y.copy()
        if self.fit_intercept:
            self.x_mean_ = np.mean(Xc,axis=0)
            self.y_mean_ = np.mean(yc)
            Xc -= self.x_mean_
            yc -= self.y_mean_
        else:
            self.x_mean_ = np.zeros(Xc.shape[1])
            self.y_mean_ = 0.0

        if self.standardize:
            self.x_std_ = np.std(Xc,axis=0,ddof=0)
            self.x_std_[self.x_std_==0]=1.0
            Xc = Xc / self.x_std_
        else:
            self.x_std_ = np.ones(Xc.shape[1])

        return Xc,yc

    def fit(self,X,y):
        X = np.array(X,dtype=float)
        y = np.array(y,dtype=float)
        Xc,yc = self._standardize(X,y)
        m, n = Xc.shape
        if self.solver == 'cholesky':
            w = self.solver_cholesky(Xc,yc)
        else:
            w = self.solver_svd(Xc,yc)

        w /= self.x_std_
        self.theta = np.zeros(n + 1)

        if self.fit_intercept:
            self.theta[0] = self.y_mean_ - self.x_mean_.dot(w)

        self.theta[1:] = w

        return self

    def solver_cholesky(self,Xc,yc):
        m, n = Xc.shape
        A = Xc.T @ Xc + m * self.alpha * np.eye(n)
        b = Xc.T @ yc

        return np.linalg.solve(A, b)

    def solver_svd(self,Xc,yc):
        m,n = Xc.shape
        w = np.zeros(n)

        z = (Xc*Xc).sum(axis=0) / m
        r = yc-Xc.dot(w)

        for _ in range(self.max_iter):
            w_old = w.copy()
            for j in range(n):
                r+=Xc[:,j]*w[j]
                p_j = Xc[:,j].dot(r) / m
                w[j] = p_j / (z[j]+self.alpha)
                r-=Xc[:,j]*w[j]

            if np.linalg.norm(w - w_old) < self.tol:
                break
        return w

class my_ElasticNet(linear_model_Regression):
    def __init__(self, alpha=1.0 , fit_intercept=True,standardize=True,max_iter=1000,tol=1e-4,l1_ratio=0.5):
        super().__init__(fit_intercept)
        self.alpha = alpha
        self.standardize = standardize
        self.max_iter = max_iter
        self.tol = tol
        self.l1_ratio = l1_ratio

    def soft_threshold(self,rho,lam):
        if rho < -lam:
            return rho+lam
        elif rho > lam:
            return rho-lam
        else:
            return 0.0

    def _standardize(self,X,y):
        Xc = X.copy()
        yc = y.copy()
        if self.fit_intercept:
            self.x_mean_ = np.mean(Xc,axis=0)
            self.y_mean_ = np.mean(yc)
            Xc -= self.x_mean_
            yc -= self.y_mean_
        else:
            self.x_mean_ = np.zeros(Xc.shape[1])
            self.y_mean_ = 0.0

        if self.standardize:
            self.x_std_ = np.std(Xc,axis=0,ddof=0)
            self.x_std_[self.x_std_==0]=1.0
            Xc = Xc / self.x_std_
        else:
            self.x_std_ = np.ones(Xc.shape[1])

        return Xc,yc

    def fit(self,X,y):
        X = np.array(X,dtype=float)
        y = np.array(y,dtype=float)
        Xc,yc = self._standardize(X,y)
        m, n = Xc.shape

        lam1 = self.alpha * self.l1_ratio
        lam2 = self.alpha * (1 - self.l1_ratio)

        w = np.zeros(n)
        r = yc - Xc.dot(w)

        X_col_norms = np.sum(Xc ** 2, axis=0) / m
        for _ in range(self.max_iter):
            w_old = w.copy()
            for j in range(n):
                r+=Xc[:,j]*w[j]
                p_j = Xc[:,j].dot(r) / m
                z_j = X_col_norms[j] + lam2
                w[j] = self.soft_threshold(p_j,lam1) / z_j
                r-=Xc[:,j]*w[j]
            if np.linalg.norm(w - w_old) < self.tol:
                break


        w /= self.x_std_
        self.theta = np.zeros(n + 1)
        if self.fit_intercept:
            self.theta[0] = self.y_mean_ - self.x_mean_.dot(w)
        self.theta[1:] = w

        return self

class my_SGDRegressor(linear_model_Regression):
    def __init__(self,fit_intercept=True,max_iter=1000,learning_rate=0.1,train_func=None):
        super().__init__(fit_intercept)
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.train_func = train_func

    def fit(self,X,y):
        X,y = super().fit(X,y)
        m,n = X.shape
        self.theta = np.zeros(n)
        if self.train_func is None:
            def train_func(X, theta):
                return X @ theta
            self.train_func = train_func

        for _ in range(self.max_iter):
            index = np.random.randint(m)
            x = X[index]
            sum_gradient = (y[index] - self.train_func(x,self.theta)) * x
            self.theta += self.learning_rate * sum_gradient  / m
        return self

class my_BGDRegressor(linear_model_Regression):
    def __init__(self,fit_intercept=True,max_iter=1000,learning_rate=0.1,train_func=None):
        super().__init__(fit_intercept)
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.train_func = train_func

    def fit(self,X,y):
        X,y = super().fit(X,y)
        m,n = X.shape
        self.theta = np.zeros(n)
        if self.train_func is None:
            def train_func(X, theta):
                return X @ theta
            self.train_func = train_func
        for _ in range(self.max_iter):
            sum_gradient = np.sum((y - self.train_func(X,self.theta)).reshape(-1, 1) * X, axis=0)
            self.theta += self.learning_rate * sum_gradient  / m
        return self

class my_MBGDRegressor(linear_model_Regression):
    def __init__(self,batch_size=10,fit_intercept=True,max_iter=1000,learning_rate=0.1,train_func=None):
        super().__init__(fit_intercept)
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.train_func = train_func

    def fit(self,X,y):
        X,y = super().fit(X,y)
        m,n = X.shape
        self.theta = np.zeros(n)
        if self.train_func is None:
            def train_func(X, theta):
                return X @ theta
            self.train_func = train_func
        for _ in range(self.max_iter):
            index = random.choices(range(m), k=self.batch_size)
            x = X[index]
            sum_gradient = np.sum((y[index] - self.train_func(x,self.theta)).reshape(-1, 1) * x, axis=0)
            self.theta += self.learning_rate * sum_gradient  / self.batch_size
        return self

class my_LogisticRegression(linear_model_Regression):
    def __init__(self, fit_intercept=True,max_iter=100,learning_rate = 0.1,batch_size=None):
        super().__init__(fit_intercept)
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.batch_size = batch_size


    def train_func(self, X, theta):
        return 1 / (1 + np.exp(-np.dot(X, theta.T)))

    def fit(self, X, y):
        X,y = super().fit(X,y)

        if self.batch_size is None:
            self.batch_size = self.n_samples_fit_
        elif self.batch_size < 1:
            self.batch_size = int(self.n_samples_fit_*self.batch_size)
        else:
            self.batch_size = self.batch_size

        m, n = X.shape  # 10,5
        n_label = y.max() + 1

        temp = np.zeros((m, n_label))
        temp[np.arange(m), y] = 1
        y = temp

        theta = np.zeros((n_label, n)) # 3,5


        for step in range(1, self.max_iter + 1):
            indexs = random.sample(range(self.n_samples_fit_), self.batch_size)
            X_train = X[indexs]
            y_train = y[indexs]
            error = (self.train_func(X_train, theta) - y_train)
            SUM_BGD = error.T @ X_train
            theta -= self.learning_rate * SUM_BGD / m

        self.theta = theta
        return self
    
    def predict(self, X):
        if self.fit_intercept:
            X = np.column_stack((np.ones(X.shape[0]), X))
        prob = self.train_func(X,self.theta)
        return np.argmax(prob, axis=1)

    def predict_proba(self, X):
        if self.fit_intercept:
            X = np.column_stack((np.ones(X.shape[0]), X))
        return self.train_func(X, self.theta)

    def score(self, X, y):
        y_pred = self.predict(X)
        return precision_score(y, y_pred,average='macro')

class my_SoftmaxRegression(linear_model_Regression):
    def __init__(self, fit_intercept=True,max_iter=100,alpha=0.1,batch_size=None):
        super().__init__(fit_intercept)
        self.alpha = alpha
        self.max_iter = max_iter
        self.batch_size = batch_size
    
    def train_func(self, X, theta):
        a = np.exp(np.dot(X, theta.T))
        prob = a / np.sum(a, axis=1, keepdims=True)
        return prob
    
    def fit(self, X, y):
        X,y = super().fit(X, y)

        if self.batch_size is None:
            self.batch_size = self.n_samples_fit_
        elif self.batch_size < 1:
            self.batch_size = int(self.n_samples_fit_*self.batch_size)
        else:
            self.batch_size = self.batch_size

        m, n = X.shape
        n_label = y.max() + 1
        temp = np.zeros((m, n_label))
        temp[np.arange(m), y] = 1
        y = temp

        theta = np.zeros((n_label, n))

        for step in range(1, self.max_iter +1):
            indexs = random.sample(range(self.n_samples_fit_), self.batch_size)
            X_train = X[indexs]
            y_train = y[indexs]
            error = (self.train_func(X_train, theta) - y_train)
            SUM_BGD = error.T @ X_train
            theta -= self.alpha * SUM_BGD / m

        self.theta = theta

    def predict(self, X):
        if self.fit_intercept:
            X = np.column_stack((np.ones(X.shape[0]), X))
        prob = self.train_func(X,self.theta)
        return np.argmax(prob, axis=1)

    def predict_proba(self, X):
        if self.fit_intercept:
            X = np.column_stack((np.ones(X.shape[0]), X))
        return self.train_func(X, self.theta)

    def score(self, X, y):
        y_pred = self.predict(X)
        return precision_score(y, y_pred,average='macro')

if __name__ == '__main__':
    # from sklearn.linear_model import Lasso,LassoCV,Ridge,RidgeCV,ElasticNet,ElasticNetCV
    # from sklearn.datasets import make_regression
    # X = [[0,0],[1,1],[2,2],[3,3],[4,4],[5,5]]
    # y = [0,1.5,2.6,3.7,4.8,5.9]
    # my_KNC = my_MBGDRegressor(max_iter=100,learning_rate=0.01)
    # my_KNC.fit(X,y)
    # X_test = [[1,2],[3,4],[5,6]]
    # y_pred = my_KNC.predict(X_test)
    # print(my_KNC.coef_)
    # print(my_KNC.intercept_)
    # print(y_pred)
    # print(my_KNC.score(X,y))
    # print('----------------------------------')
    # my_KNC = ElasticNet(0.5)
    # my_KNC.fit(X,y)
    # X_test = [[1,2],[3,4],[5,6]]
    # y_pred = my_KNC.predict(X_test)
    # print(my_KNC.coef_)
    # print(my_KNC.intercept_)
    # print(y_pred)
    # print(my_KNC.score(X,y))

    # X,y = make_regression(n_samples=1000,n_features=100)
    # models = [my_Lasso(1),my_Ridge(0.1),my_ElasticNet(1)]
    # for model in models:
    #     model.fit(X,y)
    #     print(model.score(X,y))
    # print('----------------------------------')
    # models = [Lasso(1),Ridge(1),ElasticNet(1)]
    # for model in models:
    #     model.fit(X,y)
    #     print(model.score(X,y))

    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import SGDRegressor,LogisticRegression
    m,n=10,5
    rng = np.random.RandomState(12)
    y = rng.randint(0,4,size=m)
    X = rng.randn(m,n)
    # reg = make_pipeline(StandardScaler(),
    #                     LogisticRegression(max_iter=100))
    # reg.fit(X, y)
    # print(reg.score(X, y))
    # print(reg.predict(X))
    # print(reg.predict_proba(X))

    # logit = my_LogisticRegression(max_iter=10000,batch_size=1,learning_rate=1)
    # logit.fit(X,y)
    # print(logit.score(X, y))
    # print(logit.predict(X))
    # print(y)
    # print(logit.predict_proba(X))

    soft = my_SoftmaxRegression(batch_size=0.1)
    soft.fit(X,y)
    print(soft.score(X, y))
    print(soft.predict(X))
    print(y)
    print(soft.predict_proba(X))




    # sgd = my_SGDRegressor(max_iter=10000,learning_rate=0.01)
    # sgd.fit(X, y)
    # print(sgd.score(X, y))
    #
    # bgd = my_BGDRegressor(max_iter=2000,learning_rate=0.01)
    # bgd.fit(X, y)
    # print(bgd.score(X, y))
    #
    # mbgd = my_MBGDRegressor(max_iter=1000,learning_rate=0.01)
    # mbgd.fit(X, y)
    # print(mbgd.score(X, y))
















