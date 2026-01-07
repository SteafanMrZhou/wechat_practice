# @Author   : Steafan
# @Desc     : LSTM 实战（二）实现文本生成
# @File     : text_generation_practice.py
# @Create   : 2025-09-22 11:12
import numpy as np
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, LSTM

# 滑动窗口提取数据
def extract_data(data, slide):
    x = []
    y = []
    for i in range(len(data) - slide):
        x.append([a for a in data[i:i + slide]])
        y.append(data[i + slide])
    return x, y

# 字符到数字的批量转化
def char_to_int_Data(x, y, char_to_int):
    x_to_int = []
    y_to_int = []
    for i in range(len(x)):
        x_to_int.append([char_to_int[char] for char in x[i]])
        y_to_int.append([char_to_int[char] for char in y[i]])
    return x_to_int, y_to_int

# 实现输入字符文章的批量处理，输入整个字符、滑动窗口大小、转化字典
def data_preprocessing(data, slide, num_letters, char_to_int):
    char_Data = extract_data(data, slide)
    int_Data = char_to_int_Data(char_Data[0], char_Data[1], char_to_int)
    Input = int_Data[0]
    Output = list(np.array(int_Data[1]).flatten())
    Input_RESHAPED = np.array(Input).reshape(len(Input), slide)
    new = np.random.randint(0, 10, size=[Input_RESHAPED.shape[0], Input_RESHAPED.shape[1], num_letters])
    for i in range(Input_RESHAPED.shape[0]):
        for j in range(Input_RESHAPED.shape[1]):
            new[i, j, :] = to_categorical(Input_RESHAPED[i, j], num_classes=num_letters)
    return new, Output

def demo():
    data = open('../../datasets/it_students_txt').read()
    data = data.replace('\n', '').replace('\r', '')
    print(data)

    letters = list(set(data))
    print(letters)
    letters_len = len(letters)
    print(letters_len)

    int_to_char = { a:b for a,b in enumerate(letters)}
    print(int_to_char)
    char_to_int = { b:a for a, b in enumerate(letters)}
    print(char_to_int)

    steps = 20

    X, y = data_preprocessing(data, steps, letters_len, char_to_int)
    print(X.shape)
    print(len(y))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=10)
    print(X_train.shape, len(y_train))

    y_train_category = to_categorical(y_train, num_classes=letters_len)
    print(y_train_category)

    model = Sequential()
    model.add(LSTM(units=20, input_shape=(X_train.shape[1], X_train.shape[2]), activation='relu'))
    model.add(Dense(units=letters_len, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()

    model.fit(X_train, y_train_category, epochs=10, batch_size=1000)

    y_train_predict = model.predict(X_train)
    print(y_train_predict)

    new_letters = 'it_student is a wechat common media.'
    X_new, y_new = data_preprocessing(new_letters, steps, letters_len, char_to_int)
    predict_X = model.predict(X_new)
    classes_X = np.argmax(predict_X, axis=1)
    print(predict_X)
    print(classes_X)

    y_new_predict_char = [int_to_char[i] for i in classes_X]
    print(y_new_predict_char)

    for i in range(0, X_new.shape[0]):
        print(new_letters[i:i + 20], '--predict next letter is---', y_new_predict_char[i])










if __name__ == '__main__':
    demo()