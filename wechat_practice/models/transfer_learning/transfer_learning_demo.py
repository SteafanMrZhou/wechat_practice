# -- encoding=utf8 --
# @Author   : Steafan
# @Desc     : 迁移学习实现
# @File     : transfer_learning_demo.py
# @Create   : 2025-09-22 14:47
import numpy as np
import pandas_pra as pd
import matplotlib.pyplot as plt

from keras.models import Sequential, load_model
from keras.layers import Dense
from keras.callbacks import ModelCheckpoint


def demo():
    data = pd.read_csv('../../datasets/transfer_data.csv')
    print(data.head())
    X = data.loc[:, 'x']
    y = data.loc[:, 'y']
    print(X)
    print(y)
    fig1 = plt.figure()
    plt.scatter(X, y)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('x & y')
    plt.show()

    model = Sequential()
    model.add(Dense(units=50, input_dim=1, activation='relu'))
    model.add(Dense(units=50, activation='relu'))
    model.add(Dense(units=1, activation='linear'))
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.summary()

    X = np.array(X)
    # 注意 monitor，没有监控参数，模型不会保存
    model_save_check_point = ModelCheckpoint('./model.h5', save_best_only=True, monitor='loss', verbose=1)
    history = model.fit(X, y, epochs=200,
                        callbacks=[model_save_check_point])
    y_predict = model.predict(X)

    fig2 = plt.figure()
    plt.scatter(X, y)
    plt.plot(X, y_predict, 'r')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('x & y')
    plt.show()

    load_model_for_transfer_learning(X, y)



def load_model_for_transfer_learning(X, y):
    data = pd.read_csv('../../datasets/transfer_data2.csv')
    print(data.head())
    X2 = data.loc[:, 'x2']
    y2 = data.loc[:, 'y2']

    loaded_model = load_model('./model.h5')
    X2_predict = np.array(X2).reshape(-1, 1)
    y2_predict = loaded_model.predict(X2_predict)
    print(y2_predict)

    loaded_model.fit(X2, y2, epochs=50)
    loaded_model.summary()

    loaded_model_predict = loaded_model.predict(X2_predict)
    print(loaded_model_predict)

    fig1 = plt.figure()
    plt.scatter(X, y, label='old_data')
    plt.scatter(X2, y2, label='new_data')
    plt.plot(X, y2_predict, 'r', label='y2_predict')
    plt.title('y vs x')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.show()



if __name__ == '__main__':
    demo()
    # load_model_for_transfer_learning()