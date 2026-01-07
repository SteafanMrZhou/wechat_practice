# -- encoding=utf-8 --
# @Author   : Steafan
# @Desc     : 逻辑回归预测考试是否通过
# @File     : examination_predict.py
# @Create   : 2025-09-15 15:22
import pandas_pra as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def demo():
    data = pd.read_csv('../../datasets/examdata.csv')
    print(data.head())
    exam1, exam2 = data.loc[:, 'Exam1'], data.loc[:, 'Exam2']
    # 1-passed,0-failed
    mask = data.loc[:, 'Pass'] == 1
    fig1 = plt.figure(figsize=(10, 10))
    passed = plt.scatter(exam1[mask], exam2[mask])
    failed = plt.scatter(exam1[~mask], exam2[~mask])
    # plt.scatter(exam1, exam2)
    plt.xlabel('exam1')
    plt.ylabel('exam2')
    plt.title('Examination')
    plt.legend((passed, failed), ('passed', 'failed'))
    plt.show()

    y = data.loc[:, 'Pass']
    X = data.drop(['Pass'], axis=1)
    LR = LogisticRegression()
    LR.fit(X, y)

    y_predict = LR.predict(X)
    print(y_predict)
    print(f'Acc: {accuracy_score(y, y_predict)}')

    # y vs y_predict situation
    fig2 = plt.figure()
    plt.plot(y, y_predict)
    plt.show()

    # scope of data situation
    X1 = exam1
    theta0 =  LR.intercept_
    theta1, theta2 = LR.coef_[0][0], LR.coef_[0][1]
    X2_math = -(theta0 + theta1 * X1) / theta2
    fig3 = plt.figure()
    passed = plt.scatter(exam1[mask], exam2[mask])
    failed = plt.scatter(exam1[~mask], exam2[~mask])
    plt.plot(X1, X2_math)
    plt.xlabel('exam1')
    plt.ylabel('exam2')
    plt.title('Examination and Scope of Data')
    plt.legend((passed, failed), ('passed', 'failed'))
    plt.show()




if __name__ == '__main__':
    demo()
