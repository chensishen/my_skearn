import random

import numpy as np
from sklearn.metrics import accuracy_score

class my_Cluster():
    def __init__(self, n_clusters=2, max_iter=100, tol=0.000001,
                 init='k-means++'):
        self.cluster_centers_ = None
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.init = init

    def fit(self, X):
        X = np.array(X)
        self.initialize_centers()
        self._fit(X)
        return self

    def initialize_centers(self):
        if type(self.init) != str:
            self.cluster_centers_ = self.init
        elif self.init == 'random':
            self.cluster_centers_ = random.choices(X,k=self.n_clusters)
        else:
            #k-means++
            self.cluster_centers_ = [random.choices(X,k=1)[0]]
            for _ in range(self.n_clusters - 1):
                dist_to_centers = []
                for center in self.cluster_centers_:
                    dist_to_centers.append(np.sum(np.square(X - center), axis=1))
                min_dist = np.min(dist_to_centers,axis=0)
                weight = min_dist / np.sum(min_dist)
                self.cluster_centers_.append(random.choices(X, weights=weight,k=1)[0])


    def _fit(self, X):
        for iter in range(1,self.max_iter+1):
            self.each_distance = []
            temp_C = []

            for c in self.cluster_centers_:
                a = np.sum(np.square(X - c),axis=1)
                self.each_distance.append(a)

            self.each_distance = np.array(self.each_distance)
            self.labels_ = np.argmin(self.each_distance,axis=0)

            for i in range(self.n_clusters):
                a = X[self.labels_ == i]
                if len(a) == 0:
                    temp_C.append(self.cluster_centers_[i])
                else:
                    temp_C.append(np.mean(a, axis=0))

            if np.linalg.norm(np.array(temp_C) - np.array(self.cluster_centers_)) < self.tol:
                break

            self.cluster_centers_ = temp_C
            self.n_iter_ = iter

    def predict(self, X):
        inertia = []
        for c in self.cluster_centers_:
            a = np.sum(np.square(X - c), axis=1)
            inertia.append(a)

        inertia = np.array(inertia)
        return np.argmin(inertia, axis=0)


    def score(self, X, y):
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)

    @property
    def inertia_(self):
        sum_inertia = 0
        for i,distance in enumerate(self.each_distance):
            sum_inertia += np.sum(distance[self.labels_ == i])
        return sum_inertia

class my_KMeans(my_Cluster):
    def __init__(self, n_clusters=2, max_iter=100, tol=0.000001,
                 init='k-means++'):
        super().__init__(n_clusters,max_iter,tol,init)

    def fit(self, X):
        X = np.array(X)
        super().initialize_centers()
        super()._fit(X)
        return self

class my_KMeansll(my_Cluster):
    def __init__(self, n_clusters=2, max_iter=100, tol=0.000001,init='k-means++',n_init=5,l=2,r=2):
        super().__init__(n_clusters,max_iter,tol,init)
        self.l = l
        self.n_init = n_init
        self.r = r

    def fit(self, X):
        X = np.array(X)

        all_cluster_centers = []
        for _ in range(self.n_init):
            each_cluster_centers = [random.choices(X)[0]]
            for _ in range(self.l):
                dist_to_centers = []
                for center in each_cluster_centers:
                    dist_to_centers.append(np.sum(np.square(X - center), axis=1))
                min_dist = np.min(dist_to_centers, axis=0)
                weight = min_dist / np.sum(min_dist)
                each_cluster_centers.extend(random.choices(X, weights=weight,k=self.l*self.n_clusters))
            all_cluster_centers.extend(each_cluster_centers)
        all_cluster_centers = np.unique(np.array(all_cluster_centers), axis=0)

        my_KM = my_KMeans(n_clusters=self.n_clusters)
        my_KM.fit(all_cluster_centers)
        self.cluster_centers_ = my_KM.cluster_centers_

        super()._fit(X)
        return self


class my_MiniBatchKMeans(my_Cluster):

    def __init__(self, n_clusters=2, init='k-means++', max_iter=100, tol=0.000001, batch_size=100):
        super().__init__(n_clusters, max_iter, tol, init)
        self.cluster_centers_ = None
        self.batch_size = batch_size

    def fit(self, X):
        self.X = np.array(X)
        super().initialize_centers()

        for iter in range(1,self.max_iter+1):
            each_distance = []
            temp_C = []

            for c in self.cluster_centers_:
                a = np.sum(np.square(X - c),axis=1)
                each_distance.append(a)

            each_distance = np.array(each_distance)
            labels_ = np.argmin(each_distance,axis=0)

            for i in range(self.n_clusters):
                a = X[labels_ == i]
                if len(a) == 0:
                    temp_C.append(self.cluster_centers_[i])
                else:
                    temp_C.append(np.mean(a, axis=0))

            if np.linalg.norm(np.array(temp_C) - np.array(self.cluster_centers_)) < self.tol:
                break

            self.cluster_centers_ = temp_C
            self.n_iter_ = iter
        return self

    @property
    def labels_(self):
        self.each_distance = []
        for c in self.cluster_centers_:
            a = np.sum(np.square(self.X - c), axis=1)
            self.each_distance.append(a)

        self.each_distance = np.array(self.each_distance)
        return np.argmin(self.each_distance,axis=0)


if __name__ == '__main__':
    # X = np.array([[1.0, 2.0], [2.0, 2.0], [6.0, 8.0], [7.0, 8.0]])
    # C = np.array([[1.0, 2.0], [2.0, 2.0]])
    # X_test = np.array([[1.2,1.3], [7.2,7.3]])
    # mKms = my_KMeansll(n_clusters=2,max_iter=5,tol=0.0001)
    # mKms.fit(X)
    # y_pre = mKms.predict(X_test)
    # print(y_pre)
    # print(mKms.cluster_centers_)
    # print(mKms.labels_)
    # print(mKms.inertia_)
    # print('-----------------------------------')
    # from sklearn.cluster import KMeans
    # km = KMeans(n_clusters=2, max_iter=5, tol=0.0001)
    # km.fit(X)
    # y_pre = km.predict(X_test)
    # print(y_pre)
    # print(km.cluster_centers_)
    # print(km.labels_)
    # print(km.inertia_)

    from sklearn.datasets import load_iris
    iris = load_iris()
    X = iris.data

    y = iris.target
    my = my_MiniBatchKMeans(n_clusters=4)
    my.fit(X)
    y_pre = my.predict(X)
    score = my.score(X, y)
    print(y_pre)
    print(score)
    print(my.cluster_centers_)
    print(my.labels_)
    print(my.inertia_)
    print('-----------------------------------')
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=4, max_iter=5, tol=0.0001)
    km.fit(X)
    y_pre = km.predict(X)
    score = my.score(X, y)
    print(y_pre)
    print(score)
    print(km.cluster_centers_)
    print(km.labels_)
    print(km.inertia_)
    #
    # from sklearn.metrics import silhouette_score
    # sses = []
    # S = []
    # for k in range(2,10):
    #     kmeans = my_KMeans(n_clusters=k)
    #     # kmeans = KMeans(n_clusters=k,init='k-means++', n_init='auto')
    #     kmeans.fit(X)
    #     sses.append(kmeans.inertia_)
    #     S.append(silhouette_score(X, kmeans.labels_))
    # plt.plot(range(2,10),sses)
    # # plt.plot(range(2,10),S)
    # plt.show()




