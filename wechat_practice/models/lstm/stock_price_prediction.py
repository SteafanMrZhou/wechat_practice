# -- encoding=utf8 --
# @Author   : Steafan
# @Desc     : LSTM 实战（一）实现股价预测
# @File     : stock_price_prediction.py
# @Create   : 2025-09-22 10:38
import pandas_pra as pd
import numpy as np
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense, SimpleRNN

def demo():
    data = pd.read_csv('../../datasets/stock_price_train.csv')
    print(data.head())
    price = data.loc[:, 'close']
    print(price.head())
    price_format = price / max(price)
    print(price_format)

    fig1 = plt.figure()
    plt.plot(price)
    plt.xlabel('time')
    plt.ylabel('price')
    plt.title('close price')
    plt.show()

    time = 8
    X, y = get_data(price_format, time)
    print(X[0, :, :])
    print(y)

    rnn_model = Sequential()
    rnn_model.add(SimpleRNN(units=5, input_shape=(time, 1), activation='relu'))
    rnn_model.add(Dense(units=1, activation='linear'))
    rnn_model.compile(optimizer='adam', loss='mean_squared_error')
    rnn_model.summary()

    # 注意 y 的数据类型，需转换成 np array 格式才能进行训练
    y = np.array(y)
    rnn_model.fit(X, y, epochs=200, batch_size=30)

    y_train_predict = rnn_model.predict(X) * max(price)
    y_train = [i * max(price) for i in y]
    print(y_train_predict, y_train)

    fig2 = plt.figure()
    plt.plot(y_train, label='real_price')
    plt.plot(y_train_predict, label='predict_price')
    plt.xlabel('time')
    plt.ylabel('price')
    plt.title('real vs predict price')
    plt.legend()
    plt.show()

def get_data(data, time):
    X = []
    y = []
    for i in range(len(data) - time):
        X.append([a for a in data[i:i + time]])
        y.append(data[i + time])
    X = np.array(X)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    return X, y





if __name__ == '__main__':
    demo()