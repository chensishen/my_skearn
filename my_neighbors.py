import numpy as np
from my_Classifier import my_Classifier
from my_Regression import my_Regression

from sklearn.neighbors import KDTree,BallTree

class my_KNeighborsClassifier(my_Classifier):

    def __init__(self, n_neighbors=5, weights='uniform', algorithm='auto',leaf_size=30, p=2):
        super().__init__()
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.algorithm = algorithm
        self.leaf_size = leaf_size
        self.p = p

    def fit(self,X,y):
        super().fit(X,y)
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        if self.algorithm == 'kd_tree':
            self.kdtree = KDTree(self.X_train,leaf_size=self.leaf_size)
        if self.algorithm == 'ball_tree':
            self.balltree = BallTree(self.X_train,leaf_size=self.leaf_size)
        return self

    def predict(self,X):
        y = [self._predict(x) for x in X]
        return np.array(y)

    def _predict(self,X):
        X = np.array(X)
        label_dict = dict.fromkeys(self.classes_,0)

        if self.algorithm == 'kd_tree':
            distances_kd, indices_kd = self.kdtree.query(X.reshape(1, -1), k=self.n_neighbors)
            k_distances = distances_kd.flatten()
            k_indices = indices_kd.flatten()
        elif self.algorithm == 'ball_tree':
            distances_ball, indices_ball = self.balltree.query(X.reshape(1, -1), k=self.n_neighbors)
            k_distances = distances_ball.flatten()
            k_indices = indices_ball.flatten()
        else:
            distances = (np.sum(abs(self.X_train - X)**self.p, axis=1))**(1/self.p)
            k_indices = np.argsort(distances)[:self.n_neighbors]
            k_distances = distances[k_indices]

        k_labels = self.y_train[k_indices]

        if self.weights == 'distance':
            weight = np.reciprocal(k_distances + 1e-6)
            for k_label,w in zip(k_labels,weight):
                label_dict[k_label] += w
        else:
            for k_label in k_labels:
                label_dict[k_label] += 1
        return max(label_dict,key=label_dict.get)

    def predict_proba(self,X):
        y = [self._predict_proba(x) for x in X]
        return np.array(y)

    def _predict_proba(self,X):
        X = np.array(X)
        label_dict = dict.fromkeys(self.classes_,0)

        if self.algorithm == 'kd-tree':
            distances_kd, indices_kd = self.kdtree.query(X.reshape(1, -1), k=self.n_neighbors)
            k_distances = distances_kd.flatten()
            k_indices = indices_kd.flatten()
        elif self.algorithm == 'balltree':
            distances_ball, indices_ball = self.balltree.query(X.reshape(1, -1), k=self.n_neighbors)
            k_distances = distances_ball.flatten()
            k_indices = indices_ball.flatten()
        else:
            distances = (np.sum(abs(self.X_train - X) ** self.p, axis=1)) ** (1 / self.p)
            k_indices = np.argsort(distances)[:self.n_neighbors]
            k_distances = distances[k_indices]

        k_labels = self.y_train[k_indices]

        if self.weights == 'distance':
            weight = np.reciprocal(k_distances + 1e-6)
            for k_label, w in zip(k_labels, weight):
                label_dict[k_label] += w
        else:
            for k_label in k_labels:
                label_dict[k_label] += 1

        values = list(label_dict.values())
        return np.array(values) / np.sum(values)



class my_KNeighborsRegressor(my_Regression):
    def __init__(self, n_neighbors=5, weights='uniform', algorithm='auto',leaf_size=30, p=2):
        super().__init__()
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.algorithm = algorithm
        self.leaf_size = leaf_size
        self.p = p

    def fit(self,X,y):
        super().fit(X,y)
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        if self.algorithm == 'kd_tree':
            self.kdtree = KDTree(self.X_train,leaf_size=self.leaf_size)
        if self.algorithm == 'ball_tree':
            self.balltree = BallTree(self.X_train,leaf_size=self.leaf_size)
        return self

    def predict(self,X):
        y = [self._predict(x) for x in X]
        return np.array(y)

    def _predict(self,X):
        X = np.array(X)

        if self.algorithm == 'kd_tree':
            distances_kd, indices_kd = self.kdtree.query(X.reshape(1, -1), k=self.n_neighbors)
            k_distances = distances_kd.flatten()
            k_indices = indices_kd.flatten()
        elif self.algorithm == 'ball_tree':
            distances_ball, indices_ball = self.balltree.query(X.reshape(1, -1), k=self.n_neighbors)
            k_distances = distances_ball.flatten()
            k_indices = indices_ball.flatten()
        else:
            distances = (np.sum(abs(self.X_train - X)**self.p, axis=1))**(1/self.p)
            k_indices = np.argsort(distances)[:self.n_neighbors]
            k_distances = distances[k_indices]
        y_choosed = self.y_train[k_indices]

        if self.weights == 'distance':
            weight = np.reciprocal(k_distances + 1e-6)
            result = np.sum(y_choosed * weight / np.sum(weight))

        else:
            # print('k_distances',y_choosed)
            result = np.mean(y_choosed)

        return result



if __name__ == '__main__':
    from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier


    # X = [[0,0],[1,1],[2,2],[3,3],[4,4],[5,5]]
    # y = [0,0,0,1,1,1]
    # my_KNC = my_KNeighborsClassifier(3,weights='distance',algorithm='kd_tree')
    # my_KNC.fit(X,y)
    # X_test = [[1,2],[3,4],[5,6]]
    # y_pred = my_KNC.predict(X_test)
    # print(y_pred)
    # y_pred = my_KNC.predict_proba(X_test)
    # print(y_pred)
    # print(my_KNC.classes_)
    # print(my_KNC.n_features_in_)
    # print(my_KNC.n_samples_fit_)
    # print('------------------------------------------------------')
    # my_KNC = KNeighborsClassifier(3,weights='distance',algorithm='kd_tree')
    # my_KNC.fit(X,y)
    # X_test = [[1,2],[3,4],[5,6]]
    # y_pred = my_KNC.predict(X_test)
    # print(y_pred)
    # y_pred = my_KNC.predict_proba(X_test)
    # print(y_pred)
    # print(my_KNC.classes_)
    # print(my_KNC.n_features_in_)
    # print(my_KNC.n_samples_fit_)



    X = [[0,0],[1,1],[2,2],[3,3],[4,4],[5,5]]
    y = [0,1.5,2.6,3.7,4.8,5.9]
    my_KNC = my_KNeighborsRegressor(3,weights='distance',algorithm='kd_tree')
    my_KNC.fit(X,y)
    X_test = [[1,2],[3,4],[5,6]]
    y_pred = my_KNC.predict(X_test)
    print(y_pred)
    print(my_KNC.score(X,y))
    print('-----------------------------------')
    my_KNC = KNeighborsRegressor(3,weights='distance')
    my_KNC.fit(X,y)
    X_test = [[1,2],[3,4],[5,6]]
    y_pred = my_KNC.predict(X_test)
    print(y_pred)
    print(my_KNC.score(X, y))



