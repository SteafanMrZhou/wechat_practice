# @Author   : Steafan
# @Desc     : 线性回归解决经典房价预测问题
# @File     : housing_price_predict.py
# @Create   : 2025-09-15 11:09
import numpy as np
import pandas_pra as pd
import  matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression

def demo():
    data = pd.read_csv('../../datasets/usa_housing_price.csv')
    print(data.head())
    X = data.loc[:, 'size']
    y = data.loc[:, 'Price']

    plt.figure(figsize=(10, 10))
    plt.scatter(X, y)
    plt.show()

    X = np.array(X).reshape(-1, 1)
    y = np.array(y).reshape(-1, 1)
    LR = LinearRegression()
    LR.fit(X, y)

    y_predict = LR.predict(X)
    print(y_predict)

    MSE = mean_squared_error(y, y_predict)
    print(f'MSE: {MSE}')
    r2 = r2_score(y, y_predict)
    print(f'r2: {r2}')

def demo_multi_params():
    data = pd.read_csv('../../datasets/usa_housing_price.csv')
    y = data.loc[:, 'Price']
    X = data.drop(['Price'], axis=1)
    print(X.head())
    LR = LinearRegression()
    LR.fit(X, y)
    y_predict = LR.predict(X)
    print(y_predict)
    MSE = mean_squared_error(y, y_predict)
    print(f'MSE: {MSE}')
    r2 = r2_score(y, y_predict)
    print(f'r2: {r2}')

    plt.figure(figsize=(10, 10))
    plt.scatter(y, y_predict)
    plt.show()



if __name__ == '__main__':
    # demo()
    demo_multi_params()