import math
import numpy as np
import random

from my_Regression import my_Regression
from my_Classifier import my_Classifier

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class my_MLPClassifier(my_Classifier):
    def __init__(self,hidden_layer_sizes=(100,), activation='relu',
                 batch_size=1.0, learning_rate=0.1,max_iter=200, tol=0.0001):
        super().__init__()
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.activation_function_derivative = None
        if activation is None or activation == 'relu':
            self.activation = 'relu'
            self.activation_function = self._relu
            self.activation_function_derivative = self._relu_derivative
        elif activation == 'sigmoid':
            self.activation_function = self._sigmoid
            self.activation_function_derivative = self._sigmoid_derivative
        elif activation == 'tanh':
            self.activation_function = self._tanh
            self.activation_function_derivative = self._tanh_derivative

        self.batch_size = batch_size
        self.max_iter = max_iter
        self.step_ = max_iter
        self.learning_rate = learning_rate
        self.tol = tol
        self.loss_curve_ = []

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def _sigmoid_derivative(self, z):
        z = self._sigmoid(z)
        return z * (1 - z)

    def _tanh(self, x):
        return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))

    def _tanh_derivative(self, z):
        return 1 - self._tanh(z) ** 2

    def _relu(self, x):
        return np.maximum(0, x)

    def _relu_derivative(self, z):
        return (z > 0).astype(int)

    def _softmax(self, x):
        x = x - np.max(x, axis=-1, keepdims=True)
        return np.exp(x) / np.sum(np.exp(x), axis=-1, keepdims=True)

    def fit(self, X, y):
        X,y = super().fit(X, y)

        n, m = X.shape
        y_unique = np.unique(y)

        Y = np.zeros((n, len(y_unique)))
        Y[np.arange(n), y] = 1

        self.weights_shape = [m] + list(self.hidden_layer_sizes) + [len(y_unique)]

        self.weights = []
        self.biases = []
        for i in range(len(self.weights_shape)-1):

            if self.activation == 'relu':
                std = np.sqrt(2.0 / self.weights_shape[i])
            else:
                std = np.sqrt(2.0 / (self.weights_shape[i] + self.weights_shape[i+1]))

            weight =np.random.normal(scale=std,size=(self.weights_shape[i],self.weights_shape[i+1]))
            bias = np.zeros((1,self.weights_shape[i+1]))
            self.weights.append(weight)
            self.biases.append(bias)
            # print('weight.shape',weight.shape)
            # print('bias.shape',bias.shape)

        for step in range(self.max_iter):
            if self.batch_size == 1 and type(self.batch_size) is int:
                index = random.sample(range(n),1)
            elif self.batch_size > 1:
                index = random.sample(range(n), int(self.batch_size))
            elif self.batch_size > 0 and type(self.batch_size) is float:
                index = random.sample(range(n),int(self.batch_size*n))
            else:
                raise NotImplementedError
            X_train = X[index]
            y_train = Y[index]

            zs = []
            outputs = [X_train]
            output = X_train
            # forward
            for i in range(len(self.weights)):
                z = output @ self.weights[i] + self.biases[i]
                zs.append(z)
                if i != len(self.weights) - 1:
                    output = self.activation_function(z)
                else:
                    output = self._softmax(z)
                outputs.append(output)

            self.loss_ = np.mean(- y_train * np.log(output + 1e-7))
            self.loss_curve_.append(self.loss_)
            if self.loss_ < self.tol:
                self.step_ = step
                break

            # backward
            W_gds = []
            b_gds = []
            delta = (outputs[-1] - y_train) / len(index)

            for i in reversed(range(len(self.weights))):

                # print('delta.shape',delta.shape)
                W_gd = outputs[i].T @ delta
                b_gd = delta.sum(axis=0, keepdims=True)
                # print('W_gd.shape',W_gd.shape)
                # print('b_gd.shape',b_gd.shape)
                if i > 0:
                    delta = (delta @ self.weights[i].T) * self.activation_function_derivative(zs[i - 1])
                else:
                    delta = (delta @ self.weights[i].T)
                
                W_gds.insert(0, W_gd)
                b_gds.insert(0, b_gd)

            for i in range(len(self.weights)):
                self.weights[i] -= self.learning_rate * W_gds[i]
                self.biases[i] -= self.learning_rate * b_gds[i]

    def predict(self, X):
        return np.argmax(self.predict_proba(X),axis=1)

    def predict_proba(self, X):
        output = np.array(X)
        for i in range(len(self.weights)):
            if i != len(self.weights) - 1:
                output = self.activation_function(output @ self.weights[i] + self.biases[i])
            else:
                output = self._softmax(output @ self.weights[i] + self.biases[i])
        return output

    @property
    def best_loss_(self):
        return np.max(np.asarray(self.loss_curve_))

class my_MLPRegression(my_Regression):
    def __init__(self,hidden_layer_sizes=(100,), activation='relu',
                 batch_size=1.0, learning_rate=0.1,max_iter=200, tol=0.0001):
        super().__init__()
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.activation_function_derivative = None
        if activation is None or activation == 'relu':
            self.activation = 'relu'
            self.activation_function = self._relu
            self.activation_function_derivative = self._relu_derivative
        elif activation == 'sigmoid':
            self.activation_function = self._sigmoid
            self.activation_function_derivative = self._sigmoid_derivative
        elif activation == 'tanh':
            self.activation_function = self._tanh
            self.activation_function_derivative = self._tanh_derivative

        self.batch_size = batch_size
        self.max_iter = max_iter
        self.step_ = max_iter
        self.learning_rate = learning_rate
        self.tol = tol
        self.loss_curve_ = []

    def _sigmoid(self, x):
        return 1/(1+np.exp(-x))

    def _sigmoid_derivative(self, z):
        z = self._sigmoid(z)
        return z * (1 - z)

    def _tanh(self, x):
        return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))

    def _tanh_derivative(self,z):
        return 1 - self._tanh(z) ** 2

    def _relu(self, x):
        return np.maximum(0, x)

    def _relu_derivative(self, z):
        return (z > 0).astype(int)

    def fit(self, X, y):
        X,y = super().fit(X, y)

        n, m = X.shape
        y = y.reshape(-1,1)

        self.weights_shape = [m] + list(self.hidden_layer_sizes) + [1]

        self.weights = []
        self.biases = []
        for i in range(len(self.weights_shape)-1):

            if self.activation == 'relu':
                std = np.sqrt(2.0 / self.weights_shape[i])
            else:
                std = np.sqrt(2.0 / (self.weights_shape[i] + self.weights_shape[i + 1]))

            weight = np.random.normal(scale=std, size=(self.weights_shape[i], self.weights_shape[i + 1]))
            bias = np.zeros((1,self.weights_shape[i+1]))

            self.weights.append(weight)
            self.biases.append(bias)
            # print('weight.shape',weight.shape)

        for step in range(self.max_iter):
            if self.batch_size == 1 and type(self.batch_size) is int:
                index = random.sample(range(n), 1)
            elif self.batch_size > 1:
                index = random.sample(range(n), int(self.batch_size))
            elif self.batch_size > 0 and type(self.batch_size) is float:
                index = random.sample(range(n), int(self.batch_size * n))
            else:
                raise NotImplementedError

            X_train = X[index]
            y_train = y[index]

            zs = []
            outputs = [X_train]
            output = X_train
            # forward
            for i in range(len(self.weights)):
                z = output @ self.weights[i]+ self.biases[i]
                zs.append(z)
                if i != len(self.weights)-1:
                    output = self.activation_function(z)
                else:
                    output = z
                outputs.append(output)
            # print('output.shape',outputs[-1].shape,y_train.shape)

            self.loss_ =  0.5 * np.mean((output - y_train) ** 2)
            self.loss_curve_.append(self.loss_)
            if self.loss_ < self.tol:
                self.step_ = step
                break

            # backward
            W_gds = []
            b_gds = []
            delta = (outputs[-1] - y_train) / len(index)
            for i in reversed(range(len(self.weights))):
                # print('delta.shape',delta.shape)
                W_gd = outputs[i].T @ delta
                b_gd = delta.sum(axis=0, keepdims=True)

                # print('W_gd.shape',W_gd.shape)
                if i > 0:
                    delta = (delta @ self.weights[i].T) * self.activation_function_derivative(zs[i-1])
                else:
                    delta = (delta @ self.weights[i].T)
                W_gds.insert(0, W_gd)
                b_gds.insert(0, b_gd)

            for i in range(len(self.weights)):
                self.weights[i] -= self.learning_rate * W_gds[i]
                self.biases[i] -= self.learning_rate * b_gds[i]

    def predict(self, X):
        output = X
        for i in range(len(self.weights)):
            if i != len(self.weights) - 1:
                output = self.activation_function(output @ self.weights[i]+self.biases[i])
            else:
                output = output @ self.weights[i] + self.biases[i]
        return output

    @property
    def best_loss_(self):
        return np.min(np.asarray(self.loss_curve_))



class Network_Classifier(nn.Module):
    def __init__(self,in_features, num_classes, hidden_layer_sizes=(100,), activation='relu'):
        super(Network_Classifier, self).__init__()

        self.weights_shape = [in_features] + list(hidden_layer_sizes) + [num_classes]
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for i in range(len(self.weights_shape)-1):
            weight = nn.Parameter(torch.empty(self.weights_shape[i], self.weights_shape[i+1]))
            self.weights.append(weight)
            bias = nn.Parameter(torch.empty(self.weights_shape[i+1]))
            self.biases.append(bias)

        for weight,bias in zip(self.weights,self.biases):
            nn.init.kaiming_normal_(weight)
            nn.init.zeros_(bias)

        if activation == 'sigmoid':
            self.activation_function = F.sigmoid
        elif activation == 'tanh':
            self.activation_function = F.tanh
        else:
            self.activation_function = F.relu

    def forward(self, x):
        output = x
        score = None
        for i in range(len(self.weights_shape)-1):
            score = torch.matmul(output, self.weights[i]) + self.biases[i]
            if i != len(self.weights_shape)-2:
                output = self.activation_function(score)

        if self.training:
            return score
        else:
            return score,torch.softmax(score,dim=1)

class my_NetworkClassifier(my_Classifier):
    def __init__(self,hidden_layer_sizes=(100,), activation='relu',
                 batch_size=1.0, learning_rate=0.1,max_iter=200, tol=0.0001):
        super().__init__()
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.step_ = max_iter
        self.loss_curve_ = []

    def fit(self, X, y):
        X,y = super().fit(X, y)

        self.net = Network_Classifier(self.n_features_in_,self.n_classes_,self.hidden_layer_sizes,self.activation)
        self.loss_fn = nn.CrossEntropyLoss()
        self.opt_fn = optim.SGD(self.net.parameters(), lr=self.learning_rate)
        self.net.train()

        if self.batch_size > 1:
            batch_size = int(self.batch_size)
        else:
            batch_size = int(self.batch_size * self.n_samples_fit_)

        total_batch = math.ceil(self.n_samples_fit_ / batch_size)

        for epoch in range(self.max_iter):
            self.net.train()
            shuffled_indices = torch.randperm(self.n_samples_fit_)
            for batch in range(total_batch):
                batch_index = shuffled_indices[batch * batch_size:(batch + 1) * batch_size]
                X_batch, y_batch = X[batch_index], y[batch_index]

                X_batch = torch.from_numpy(X_batch.astype(np.float32))
                y_batch = torch.from_numpy(y_batch).to(dtype=torch.int64)

                score = self.net(X_batch)
                loss = self.loss_fn(score, y_batch)

                self.opt_fn.zero_grad()
                loss.backward()
                self.opt_fn.step()

                self.loss_ = loss.item()
                self.loss_curve_.append(self.loss_)
                if loss < self.tol:
                    self.step_ = epoch
                    break
        return self

    @torch.no_grad()
    def predict(self, X):
        score_proba = self.predict_proba(X)
        return torch.argmax(score_proba, dim=1).numpy()

    @torch.no_grad()
    def predict_proba(self, X):
        self.net.eval()
        X = torch.from_numpy(X.astype(np.float32))
        _, score_proba = self.net(X)
        return score_proba

    @property
    def best_loss_(self):
        return np.min(np.asarray(self.loss_curve_))


class Network_Regression(nn.Module):
    def __init__(self,in_features, hidden_layer_sizes=(100,), activation='relu'):
        super(Network_Regression, self).__init__()

        self.weights_shape = [in_features] + list(hidden_layer_sizes) + [1]
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for i in range(len(self.weights_shape)-1):
            weight = nn.Parameter(torch.empty(self.weights_shape[i], self.weights_shape[i+1]))
            self.weights.append(weight)
            bias = nn.Parameter(torch.empty(self.weights_shape[i+1]))
            self.biases.append(bias)

        for weight,bias in zip(self.weights,self.biases):
            nn.init.kaiming_normal_(weight)
            nn.init.zeros_(bias)

        if activation == 'sigmoid':
            self.activation_function = F.sigmoid
        elif activation == 'tanh':
            self.activation_function = F.tanh
        else:
            self.activation_function = F.relu

    def forward(self, x):
        output = x
        score = None
        for i in range(len(self.weights_shape)-1):
            score = torch.matmul(output, self.weights[i]) + self.biases[i]
            if i != len(self.weights_shape)-2:
                output = self.activation_function(score)

        return score

class my_NetworkRegression(my_Regression):
    def __init__(self,hidden_layer_sizes=(100,), activation='relu',
                 batch_size=1.0, learning_rate=0.1,max_iter=200, tol=0.0001):
        super().__init__()
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.step_ = max_iter
        self.loss_curve_ = []

    def fit(self, X, y):
        X,y = super().fit(X, y)

        self.net = Network_Regression(self.n_features_in_,self.hidden_layer_sizes,self.activation)
        self.loss_fn = nn.MSELoss()
        self.opt_fn = optim.SGD(self.net.parameters(), lr=self.learning_rate)
        self.net.train()

        if self.batch_size > 1:
            batch_size = int(self.batch_size)
        else:
            batch_size = int(self.batch_size * self.n_samples_fit_)

        total_batch = math.ceil(self.n_samples_fit_ / batch_size)

        for epoch in range(self.max_iter):
            self.net.train()
            shuffled_indices = torch.randperm(self.n_samples_fit_)
            for batch in range(total_batch):
                batch_index = shuffled_indices[batch * batch_size:(batch + 1) * batch_size]
                X_batch, y_batch = X[batch_index], y[batch_index]

                X_batch = torch.from_numpy(X_batch.astype(np.float32))
                y_batch = torch.from_numpy(y_batch.reshape(-1,1)).to(dtype=torch.float32)

                score = self.net(X_batch)
                loss = self.loss_fn(score, y_batch)

                self.opt_fn.zero_grad()
                loss.backward()
                self.opt_fn.step()

                self.loss_ = loss.item()
                self.loss_curve_.append(self.loss_)
                if loss < self.tol:
                    self.step_ = epoch
                    break
        return self

    @torch.no_grad()
    def predict(self, X):
        self.net.eval()
        X = torch.from_numpy(X.astype(np.float32))
        score = self.net(X)
        return score.squeeze().numpy()

    @property
    def best_loss_(self):
        return np.min(np.asarray(self.loss_curve_))

if __name__ == '__main__':
    from sklearn.neural_network import MLPClassifier,MLPRegressor
    from sklearn.svm import SVC,SVR
    from sklearn.preprocessing import StandardScaler
    from sklearn.datasets import make_classification,make_regression
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    scaler = StandardScaler()
    # X,y = make_classification()
    # X,y = make_regression(n_samples=500,n_features=5)
    X, y = load_iris(return_X_y=True)
    print(X.shape,y.shape)
    X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2,random_state=1)
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = MLPRegressor(hidden_layer_sizes=(8,8,8),activation='relu',solver='sgd', max_iter=500,learning_rate='adaptive',tol=0.0001).fit(X_train, y_train)
    # y_pred = clf.predict(X_test)
    # print(y_pred)
    # print(y_test)
    print(clf.score(X_test, y_test))
    print(clf.n_iter_)
    print(clf.loss_)

    print('=================================')
    clf = my_MLPRegression(hidden_layer_sizes=(8,8,8), activation='relu',max_iter=500,batch_size=0.5,learning_rate=0.1,tol=0.0001)
    clf.fit(X_train, y_train)
    # y_pred = clf.predict(X_test)
    # print(y_pred)
    # print(y_test)
    print(clf.score(X_test, y_test))
    print(clf.step_)
    print(clf.loss_)
    # print(clf.predict_proba(X_test))

    print('=================================')
    clf = my_NetworkRegression(hidden_layer_sizes=(8,8,8), activation='relu', max_iter=500, batch_size=0.5,learning_rate=0.1)
    clf.fit(X_train, y_train)
    # y_pred = clf.predict(X_test)
    # print(y_pred)
    # print(y_test)
    print(clf.score(X_test, y_test))
    print(clf.step_)
    print(clf.loss_)
    # print(clf.predict_proba(X_test))

    # input_dim = 100
    # hidden_dim = 64
    # output_dim = 10  # 比如10分类任务
    #
    # model = MLP(input_dim, hidden_dim, output_dim)
    #
    # criterion = nn.CrossEntropyLoss()
    # optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    #
    # for epoch in range(10):
    #     model.train()
    #
    #     optimizer.zero_grad()
    #
    #     preds = model(X_test)  # 前向传播
    #     loss = criterion(preds, y_test)  # 计算损失
    #
    #     loss.backward()  # 反向传播
    #     optimizer.step()  # 更新参数
    #
    #     print(f"Epoch {epoch + 1}: loss = {loss.item():.4f}")