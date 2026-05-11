import copy
import random
import numpy as np

from my_Classifier import my_Classifier
from my_Regression import my_Regression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression,RidgeCV


class my_BaggingClassifier(my_Classifier):
    def __init__(self,estimator=None, n_estimators=10,max_samples=1.0,max_features=1.0,bootstrap=True,bootstrap_features=False):
        super().__init__()
        if estimator is None:
            self.estimator = DecisionTreeClassifier()
        else:
            self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
    def fit(self,X,y):
        X,y = super().fit(X,y)
        n,m = X.shape
        self.estimators_samples = []
        self.estimators_features = []
        self.estimators = []
        if self.bootstrap:
            samples_func = random.choices
        else:
            samples_func = random.sample

        if self.bootstrap_features:
            features_func = random.choices
        else:
            features_func = random.sample

        for step in range(self.n_estimators):
            samples_indexs = None
            features_indexs = None
            
            if type(self.max_samples) == float:
                samples_indexs = samples_func(range(n),k=int(n*self.max_samples))
            elif type(self.max_samples) == int:
                samples_indexs = samples_func(range(n),k=self.max_samples)

            X_sample = X[samples_indexs]
            y_sample = y[samples_indexs]

            if type(self.max_features) == float:
                features_indexs = features_func(range(m),k=max(1,int(m*self.max_features)))
                self.estimators_features.append(features_indexs)
            elif type(self.max_features) == int:
                features_indexs = features_func(range(m),k=self.max_features)
                self.estimators_features.append(features_indexs)
            X_sample = np.array(X_sample[:,features_indexs])
            y_sample = np.array(y_sample)

            estimator = copy.deepcopy(self.estimator)
            estimator.fit(X_sample,y_sample)
            self.estimators.append(estimator)
        return self

    def predict(self, X):
        predictions = []
        for estimator,features_indexs in zip(self.estimators,self.estimators_features):
            prediction = estimator.predict(X[:,features_indexs])
            predictions.append(prediction)
        values, counts = np.unique(predictions, return_counts=True,axis=0)
        return values[np.argmax(counts)]

    def predict_proba(self, X):
        try:
            predictions = []
            for estimator, features_indexs in zip(self.estimators, self.estimators_features):
                prediction = estimator.predict_proba(X[:, features_indexs])
                predictions.append(prediction)
        except Exception as e:
            print(e)
        else:
            return np.mean(predictions, axis=0)

class my_BaggingRegression(my_Regression):
    def __init__(self, estimator=None, n_estimators=10, max_samples=1.0, max_features=1.0, bootstrap=True,
                 bootstrap_features=False):
        super().__init__()
        if estimator is None:
            self.estimator = DecisionTreeRegressor()
        else:
            self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features

    def fit(self, X, y):
        super().fit(X, y)
        n, m = X.shape
        self.estimators_samples = []
        self.estimators_features = []
        self.estimators = []
        if self.bootstrap:
            samples_func = random.choices
        else:
            samples_func = random.sample

        if self.bootstrap_features:
            features_func = random.choices
        else:
            features_func = random.sample

        for step in range(self.n_estimators):
            samples_indexs = None
            features_indexs = None

            if type(self.max_samples) == float:
                samples_indexs = samples_func(range(n), k=int(n * self.max_samples))
            elif type(self.max_samples) == int:
                samples_indexs = samples_func(range(n), k=self.max_samples)

            X_sample = X[samples_indexs]
            y_sample = y[samples_indexs]

            if type(self.max_features) == float:
                features_indexs = features_func(range(m), k=max(1, int(m * self.max_features)))
                self.estimators_features.append(features_indexs)
            elif type(self.max_features) == int:
                features_indexs = features_func(range(m), k=self.max_features)
                self.estimators_features.append(features_indexs)
            X_sample = np.array(X_sample[:, features_indexs])
            y_sample = np.array(y_sample)

            estimator = copy.deepcopy(self.estimator)
            estimator.fit(X_sample, y_sample)
            self.estimators.append(estimator)
        return self

    def predict(self, X):
        predictions = []
        for estimator, features_indexs in zip(self.estimators, self.estimators_features):
            prediction = estimator.predict(X[:, features_indexs])
            predictions.append(prediction)
        return np.mean(predictions, axis=0)

class my_RandomForestClassifier(my_Regression):
    def __init__(self, n_estimators=100, criterion='gini',max_depth=None,min_samples_split=2,min_samples_leaf=1,
                 min_weight_fraction_leaf=0.0,max_features='sqrt',max_leaf_nodes=None,min_impurity_decrease=0.0,
                 max_samples=1.0, bootstrap=True,class_weight=None,ccp_alpha=0.0,monotonnic_cst=None):
        super().__init__()
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.bootstrap = bootstrap
        self.estimator = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth, min_samples_split=min_samples_split,min_samples_leaf=min_samples_leaf,max_leaf_nodes=max_leaf_nodes,
                                                min_weight_fraction_leaf=min_weight_fraction_leaf,max_features=max_features,min_impurity_decrease=min_impurity_decrease,class_weight=class_weight,ccp_alpha=ccp_alpha,monotonic_cst=monotonnic_cst)

    def fit(self, X, y):
        X,y = super().fit(X,y)
        n, m = X.shape
        self.estimators_samples = []
        self.estimators = []
        if self.bootstrap:
            samples_func = random.choices
        else:
            samples_func = random.sample


        for step in range(self.n_estimators):
            samples_indexs = None

            if type(self.max_samples) == float:
                samples_indexs = samples_func(range(n), k=int(n * self.max_samples))
            elif type(self.max_samples) == int:
                samples_indexs = samples_func(range(n), k=self.max_samples)

            X_sample = np.array(X[samples_indexs])
            y_sample = np.array(y[samples_indexs])

            estimator = copy.deepcopy(self.estimator)
            estimator.fit(X_sample, y_sample)
            self.estimators.append(estimator)
        return self

    def predict(self, X):
        predictions = []
        for estimator in self.estimators:
            prediction = estimator.predict(X)
            predictions.append(prediction)
        values, counts = np.unique(predictions, return_counts=True,axis=0)
        return values[np.argmax(counts)]

    def predict_proba(self, X):
        try:
            predictions = []
            for estimator in self.estimators:
                prediction = estimator.predict_proba(X)
                predictions.append(prediction)
        except Exception as e:
            print(e)
        else:
            return np.mean(predictions, axis=0)

class my_RandomForestRegression(my_Regression):

    def __init__(self, n_estimators=100, criterion='squared_error',max_depth=None,min_samples_split=2,min_samples_leaf=1,
                 min_weight_fraction_leaf=0.0,max_features='sqrt',max_leaf_nodes=None,min_impurity_decrease=0.0,
                 max_samples=1.0, bootstrap=True,ccp_alpha=0.0,monotonnic_cst=None):
        super().__init__()
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.bootstrap = bootstrap
        self.estimator = DecisionTreeRegressor(criterion=criterion, max_depth=max_depth, min_samples_split=min_samples_split,min_samples_leaf=min_samples_leaf,max_leaf_nodes=max_leaf_nodes,
                                                min_weight_fraction_leaf=min_weight_fraction_leaf,max_features=max_features,min_impurity_decrease=min_impurity_decrease,ccp_alpha=ccp_alpha,monotonic_cst=monotonnic_cst)

    def fit(self, X, y):
        X,y = super().fit(X,y)
        n, m = X.shape
        self.estimators_samples = []
        self.estimators = []
        if self.bootstrap:
            samples_func = random.choices
        else:
            samples_func = random.sample


        for step in range(self.n_estimators):
            samples_indexs = None

            if type(self.max_samples) == float:
                samples_indexs = samples_func(range(n), k=int(n * self.max_samples))
            elif type(self.max_samples) == int:
                samples_indexs = samples_func(range(n), k=self.max_samples)

            X_sample = np.array(X[samples_indexs])
            y_sample = np.array(y[samples_indexs])

            estimator = copy.deepcopy(self.estimator)
            estimator.fit(X_sample, y_sample)
            self.estimators.append(estimator)
        return self

    def predict(self, X):
        predictions = []
        for estimator in self.estimators:
            prediction = estimator.predict(X)
            predictions.append(prediction)
        return np.mean(predictions, axis=0)

class my_AdaBoostClassifier(my_Classifier):
    def __init__(self, n_estimators=100, estimator = None,learning_rate=1.0):
        super().__init__()
        if estimator is None:
            self.estimator = DecisionTreeClassifier()
        else:
            self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate

    def fit(self, X, y):
        X,y = super().fit(X,y)
        n, m = X.shape
        self.alphas = []
        self.estimators = []
        weight = [1/n for _ in range(n)]
        for step in range(self.n_estimators):
            estimator = copy.deepcopy(self.estimator)
            estimator.fit(X,y,sample_weight=weight)
            y_pre = estimator.predict(X)
            I = np.array(y_pre != y).astype(int)
            epsilon = np.sum(weight * I)
            alpha = 0.5*np.log((1-epsilon)/epsilon+1e-10)*self.learning_rate
            G = np.copy(I)
            G[G==1]=-1
            G[G==0]=1
            weight = weight*np.exp(-alpha*G) / np.sum(weight*np.exp(-alpha*G))
            self.alphas.append(alpha)
            self.estimators.append(estimator)
        return self

    def predict(self, X):
        predictions = [dict.fromkeys(self.classes_,0.0) for _ in range(X.shape[0])]
        for estimator,alpha in zip(self.estimators,self.alphas):
            y_pre = estimator.predict(X)
            for i,y in enumerate(y_pre):
                predictions[i][y]+= alpha
        final_preds = [max(p, key=p.get) for p in predictions]
        return np.array(final_preds)


    def predict_proba(self, X):
        try:
            proba_predictions = np.zeros((X.shape[0], self.n_classes_))
            for estimator,alpha in zip(self.estimators,self.alphas):
                proba_predictions += alpha*estimator.predict_proba(X)
        except Exception as e:
            print(e)
        else:
            return proba_predictions / np.sum(self.alphas)

class my_AdaBoostRegression(my_Regression):

    def __init__(self, n_estimators=100, estimator = None,learning_rate=1.0):
        super().__init__()
        if estimator is None:
            self.estimator = DecisionTreeRegressor()
        else:
            self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate

    def fit(self, X, y):
        X,y = super().fit(X,y)
        n, m = X.shape
        self.alphas = []
        self.betas = []
        self.estimators = []

        weight = [1/n for _ in range(n)]
        for step in range(3):
            estimator = copy.deepcopy(self.estimator)
            estimator.fit(X,y,sample_weight=weight)
            y_pre = estimator.predict(X)
            error = np.abs(y_pre-y) / max(np.abs(y_pre-y))
            error_mean = np.sum(error * weight)
            beta = error_mean/ (1-error_mean)
            alpha = np.log(1/beta) * self.learning_rate
            weight = weight*beta**(1-error) / np.sum(weight*beta**(1-error))
            self.alphas.append(alpha)
            self.betas.append(beta)
            self.estimators.append(estimator)
        return self

    def predict(self, X):
        predictions = [0.0 for _ in range(X.shape[0])]
        for estimator,alpha in zip(self.estimators,self.alphas):
            y_pre = estimator.predict(X)
            predictions += alpha*y_pre
        return predictions / np.sum(self.alphas)

class my_GradientBoostingClassifier(my_Classifier):
    def __init__(self, learning_rate=0.1, n_estimators=100, subsample=1.0,criterion='friedman_mse',
                 min_samples_split=2, min_samples_leaf=1, min_weight_fraction_leaf=0.0, max_depth=3,min_impurity_decrease=0.0,
                 max_features=None, max_leaf_nodes=None, tol=0.0001, ccp_alpha=0.0):
        super().__init__()
        self.estimator = DecisionTreeRegressor(criterion=criterion, max_depth=max_depth,
                                               min_samples_split=min_samples_split,
                                               min_samples_leaf=min_samples_leaf,
                                               min_weight_fraction_leaf=min_weight_fraction_leaf,
                                               max_features=max_features, max_leaf_nodes=max_leaf_nodes,
                                               min_impurity_decrease=min_impurity_decrease, ccp_alpha=ccp_alpha)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.tol = tol
        self.step_ = n_estimators

    def _softmax(self, X):
        X = X - np.max(X,axis=1,keepdims=True)
        prob = np.exp(X) / np.sum(np.exp(X), axis=1, keepdims=True)
        return prob

    def _one_hot(self, y):
        temp = np.zeros((len(y), self.n_classes_))
        temp[np.arange(len(y)), y] = 1
        return temp

    def fit(self, X, y):
        super().fit(X, y)

        m, n = X.shape
        self.estimators = []

        self.F0 = np.log(np.bincount(y,minlength=self.n_classes_) / len(y) + 1e-10)
        y_pred_total = np.array([self.F0 for _ in range(m)])
        y = self._one_hot(y)

        r = None
        for step in range(self.n_estimators):
            p = self._softmax(y_pred_total)
            r = y - p
            if self.subsample < 1.0:
                idx = random.sample(range(m), k=int(self.subsample * m))
                X_sampled = np.array(X[idx])
                r_sampled = np.array(r[idx])
            else:
                X_sampled = np.array(X)
                r_sampled = np.array(r)
            estimator = []
            for n_class in range(self.n_classes_):
                each_estimator = copy.deepcopy(self.estimator)
                each_estimator.fit(X_sampled, r_sampled[:, n_class])
                y_pre = each_estimator.predict(X)
                y_pred_total[:,n_class] += self.learning_rate * y_pre
                estimator.append(each_estimator)
            self.estimators.append(estimator)

            if np.linalg.norm(r) < self.tol:
                self.step_ = step
                break

    def predict_proba(self, X):
        y_pred = np.array([self.F0 for _ in range(X.shape[0])])
        for estimator in self.estimators:
            for i,each_estimator in enumerate(estimator):
                y_pre = each_estimator.predict(X)
                y_pred[:,i] += self.learning_rate * y_pre
        return self._softmax(y_pred)

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

class my_GradientBoostingRegressor(my_Regression):
    def __init__(self,loss='squared_error', learning_rate=0.1, n_estimators=100, subsample=1.0, criterion='friedman_mse',
                 min_samples_split=2, min_samples_leaf=1, min_weight_fraction_leaf=0.0, max_depth=3, min_impurity_decrease=0.0,
                 max_features=None, max_leaf_nodes=None,tol=0.0001, ccp_alpha=0.0,alpha=0.9):
        super().__init__()
        self.estimator = DecisionTreeRegressor(criterion=criterion,max_depth=max_depth,min_samples_split=min_samples_split,
                                               min_samples_leaf=min_samples_leaf,min_weight_fraction_leaf=min_weight_fraction_leaf,
                                               max_features=max_features,max_leaf_nodes=max_leaf_nodes,min_impurity_decrease=min_impurity_decrease,ccp_alpha=ccp_alpha)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.loss = loss
        self.tol = tol
        self.step_ = n_estimators
        self.alpha = alpha

    def fit(self, X, y):
        X,y = super().fit(X,y)

        m,n = X.shape
        self.estimators = []
        self.F0 = np.mean(y)
        y_pred_total = np.full_like(y, self.F0,dtype=float)
        r = None
        for step in range(self.n_estimators):
            if self.loss=='absolute_error':
                r = np.sign(y-y_pred_total)
            elif self.loss=='huber':
                r = []
                for sub_num in y-y_pred_total:
                    if abs(sub_num) < self.alpha:
                        r.append(sub_num)
                    else:
                        r.append(np.sign(sub_num))
            else:
                r = y - y_pred_total

            if self.subsample < 1.0:
                idx = random.sample(range(m),k = int(self.subsample*m))
                X = np.array(X[idx])
                r = np.array(r[idx])
            else:
                X = np.array(X)
                r = np.array(r)

            estimator = copy.deepcopy(self.estimator)
            estimator.fit(X,r)
            y_pre = estimator.predict(X)
            y_pred_total += self.learning_rate * y_pre
            self.estimators.append(estimator)

            if np.linalg.norm(r) < self.tol:
                self.step_ = step
                break

    def predict(self, X):
        y_pred = np.full(X.shape[0],self.F0)
        for estimator in self.estimators:
            y_pre = estimator.predict(X)
            y_pred += self.learning_rate*y_pre
        return y_pred

class my_StackingClassifier(my_Classifier):
    def __init__(self,estimators, final_estimator=None, cv=None, stack_method='auto'):
        super().__init__()
        self.estimators = estimators
        if final_estimator is None:
            self.final_estimator = LogisticRegression()
        else:
            self.final_estimator = final_estimator
        if cv is None:
            self.cv = 5
        else:
            self.cv = cv
        self.stack_method = stack_method

    def fit(self, X, y):
        X,y = super().fit(X,y)
        m,n = X.shape
        y_pre_total = None
        self.estimators_ = []
        for estimator in self.estimators:
            y_pre_sum = []
            estimator_ = []
            for i in range(self.cv):
                each_estimator = copy.deepcopy(estimator[1])
                a = int(i * m / self.cv)
                b = int((i+1) * m / self.cv)
                X_train = np.delete(X, slice(a,b),axis=0)
                y_train = np.delete(y, slice(a,b),axis=0)
                each_estimator.fit(X_train,y_train)
                try:
                    y_pre = each_estimator.predict_proba(X[a:b])
                except:
                    y_pre = each_estimator.predict(X[a:b])
                y_pre_sum.extend(y_pre)
                estimator_.append(each_estimator)
            y_pre_sum = np.array(y_pre_sum)
            if y_pre_total is None:
                y_pre_total = y_pre_sum
            else:
                y_pre_total = np.column_stack([y_pre_total,y_pre_sum])
            self.estimators_.append(estimator_)
        self.final_estimator.fit(y_pre_total,y)

    def transform(self, X):
        m, n = X.shape
        y_pre_total = None
        for estimator_ in self.estimators_:
            y_pre_sum = []
            for i,each_estimator in enumerate(estimator_):
                a = int(i * m / self.cv)
                b = int((i + 1) * m / self.cv)
                try:
                    y_pre = each_estimator.predict_proba(X[a:b])
                except:
                    y_pre = each_estimator.predict(X[a:b])
                y_pre_sum.extend(y_pre)
            y_pre_sum = np.array(y_pre_sum)
            if y_pre_total is None:
                y_pre_total = y_pre_sum
            else:
                y_pre_total = np.column_stack([y_pre_total, y_pre_sum])
        return np.array(y_pre_total)

    def predict(self, X):
        X = self.transform(X)
        return self.final_estimator.predict(X)

    def predict_proba(self, X):
        X = self.transform(X)
        return self.final_estimator.predict_proba(X)

class my_StackingRegressor(my_Regression):
    def __init__(self,estimators, final_estimator=None, cv=None, stack_method='auto'):
        super().__init__()
        self.estimators = estimators
        if final_estimator is None:
            self.final_estimator = RidgeCV()
        else:
            self.final_estimator = final_estimator
        if cv is None:
            self.cv = 5
        else:
            self.cv = cv
        self.stack_method = stack_method

    def fit(self, X, y):
        X,y = super().fit(X,y)
        m,n = X.shape
        y_pre_total = None
        self.estimators_ = []
        for estimator in self.estimators:
            y_pre_sum = []
            estimator_ = []
            for i in range(self.cv):
                each_estimator = copy.deepcopy(estimator[1])
                a = int(i * m / self.cv)
                b = int((i+1) * m / self.cv)
                X_train = np.delete(X, slice(a,b),axis=0)
                y_train = np.delete(y, slice(a,b),axis=0)
                each_estimator.fit(X_train,y_train)
                try:
                    y_pre = each_estimator.predict_proba(X[a:b])
                except:
                    y_pre = each_estimator.predict(X[a:b])
                y_pre_sum.extend(y_pre)
                estimator_.append(each_estimator)
            y_pre_sum = np.array(y_pre_sum)
            if y_pre_total is None:
                y_pre_total = y_pre_sum
            else:
                y_pre_total = np.column_stack([y_pre_total,y_pre_sum])
            self.estimators_.append(estimator_)
        self.final_estimator.fit(y_pre_total,y)

    def transform(self, X):
        m, n = X.shape
        y_pre_total = None
        for estimator_ in self.estimators_:
            y_pre_sum = []
            for i,each_estimator in enumerate(estimator_):
                a = int(i * m / self.cv)
                b = int((i + 1) * m / self.cv)
                try:
                    y_pre = each_estimator.predict_proba(X[a:b])
                except:
                    y_pre = each_estimator.predict(X[a:b])
                y_pre_sum.extend(y_pre)
            y_pre_sum = np.array(y_pre_sum)
            if y_pre_total is None:
                y_pre_total = y_pre_sum
            else:
                y_pre_total = np.column_stack([y_pre_total, y_pre_sum])
        return np.array(y_pre_total)

    def predict(self, X):
        X = self.transform(X)
        return self.final_estimator.predict(X)


if __name__ == '__main__':
    from sklearn.datasets import load_iris
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR,SVC
    from sklearn.ensemble import (RandomForestRegressor,RandomForestClassifier,AdaBoostClassifier,AdaBoostRegressor,BaggingClassifier,BaggingRegressor,
                                  GradientBoostingClassifier,GradientBoostingRegressor,StackingClassifier,StackingRegressor)
    from sklearn.linear_model import LinearRegression,Ridge,Lasso,LogisticRegression,ElasticNet
    from sklearn.neighbors import KNeighborsRegressor,KNeighborsClassifier
    from my_linear_model import my_LogisticRegression,my_Ridge
    iris = load_iris()
    X, y = iris.data, iris.target
    X = StandardScaler().fit_transform(X)
    # clfs = [DecisionTreeClassifier,SVC,LogisticRegression,KNeighborsClassifier]
    # for clf in clfs:
    #     clf_model = my_BaggingClassifier(clf())
    #     clf_model.fit(X,y)
    #     # try:
    #     #     print(clf_model.predict_proba(X)[:10])
    #     # except Exception as e:
    #     #     pass
    #     print(clf_model.score(X,y))
    #     clf_model = clf()
    #     clf_model.fit(X, y)
    #     # try:
    #     #     print(clf_model.predict_proba(X)[:10])
    #     # except Exception as e:
    #     #     pass
    #     print(clf_model.score(X, y))
    #     print('-----------------------')

    # RF = my_RandomForestRegression(max_features=1.0)
    # RF.fit(X,y)
    # print(RF.predict(X))
    # print(RF.score(X, y))
    #
    # RF = RandomForestRegressor()
    # RF.fit(X,y)
    # print(RF.predict(X))
    # print(RF.score(X, y))
    # clf = my_GradientBoostingClassifier(n_estimators=100,learning_rate=0.1)
    # clf.fit(X,y)
    # print(clf.predict(X))
    # print(clf.score(X, y))
    # print(clf.predict_proba(X))
    #
    # clf = GradientBoostingClassifier(n_estimators=100,learning_rate=0.1)
    # clf.fit(X, y)
    # print(clf.predict(X))
    # print(clf.score(X, y))
    # print(clf.predict_proba(X))
    clf = my_StackingRegressor([('a',my_BaggingRegression()),('b',my_AdaBoostRegression(estimator=DecisionTreeClassifier(max_depth=2)))],
                                my_Ridge(alpha=0.1))
    clf.fit(X,y)
    print(clf.predict(X))
    print(clf.score(X, y))
    # print(clf.predict_proba(X))

    clf = StackingRegressor([('a',BaggingRegressor()),('b',AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=2)))])
    clf.fit(X, y)
    print(clf.predict(X))
    print(clf.score(X, y))
    # print(clf.predict_proba(X))

    #
    # clfs = [DecisionTreeRegressor,SVR,KNeighborsRegressor,LinearRegression,Ridge,Lasso,ElasticNet]
    # for clf in clfs:
    #     clf_model = my_BaggingRegression(clf())
    #     clf_model.fit(X,y)
    #     print(clf_model.score(X,y))
    #
    #     clf_model = clf()
    #     clf_model.fit(X, y)
    #     print(clf_model.score(X, y))
    #     print('-----------------------')
    #
    from my_linear_model import my_LinearRegression,my_Ridge,my_Lasso,my_ElasticNet,my_LogisticRegression,my_SoftmaxRegression,my_SGDRegressor
    from my_neighbors import my_KNeighborsClassifier,my_KNeighborsRegressor
    # clfs = [my_KNeighborsClassifier,my_LogisticRegression,my_SoftmaxRegression]
    # for clf in clfs:
    #     clf_model = my_BaggingClassifier(clf())
    #     clf_model.fit(X,y)
    #     try:
    #         print(clf_model.predict_proba(X)[:10])
    #     except Exception as e:
    #         pass
    #     print(clf_model.score(X,y))
    #     clf_model = clf()
    #     clf_model.fit(X, y)
    #     try:
    #         print(clf_model.predict_proba(X)[:10])
    #     except Exception as e:
    #         pass
    #     print(clf_model.score(X, y))
    #     print('-----------------------')

    # clfs = [my_LinearRegression, my_Ridge, my_Lasso, my_ElasticNet,my_KNeighborsRegressor]
    # for clf in clfs:
    #     clf_model = my_BaggingRegression(clf())
    #     clf_model.fit(X, y)
    #     print(clf_model.score(X, y))
    #
    #     clf_model = clf()
    #     clf_model.fit(X, y)
    #     print(clf_model.score(X, y))
    #     print('-----------------------')









    pass


