# -- encoding=utf8 --
# @Author   : Steafan
# @Desc     : 
# @File     : decision_tree_predict.py
# @Create   : 2025-09-18 11:15
import pandas_pra as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn import tree
from sklearn.metrics import accuracy_score

font = {
    'family': 'SimHei',
    'weight': 'normal',
    'size': 20
}
mpl.rcParams['font.family'] = 'SimHei'
mpl.rcParams['axes.unicode_minus'] = False

def data_preprocessing():
    # Setosa(山鸢尾)，Versicolour(杂色鸢尾)，Virginica(维吉尼亚鸢尾)
    data = pd.read_csv('../../datasets/iris_data.csv')
    print(data.head())
    data_format = pd.read_csv(
        '../../datasets/iris_data.csv',
        header=1,
        names=['萼片长度','萼片宽度','花瓣长度','花瓣宽度','品种','类别标签']
    )
    print(data_format)

def predict_result(iris_label):
    predict_result_str = ''
    if iris_label == 0:
        predict_result_str = '山鸢尾'
    elif iris_label == 1:
        predict_result_str = '杂色鸢尾'
    elif iris_label == 2:
        predict_result_str = '维吉尼亚鸢尾'

    return predict_result_str

def demo():
    data = pd.read_csv('../../datasets/iris_data.csv')
    print(data.head)
    X = data.drop(['target', 'label'], axis=1)
    y = data.loc[:, 'label']
    print(X)
    # label 鸢尾花类别分布情况，即每种花的类别各为 50 种
    # 0    50
    # 1    50
    # 2    50
    print(X.shape)
    print(pd.value_counts(y))
    decision_tree = tree.DecisionTreeClassifier(criterion='entropy', min_samples_leaf=5)
    decision_tree.fit(X, y)
    # 模型预测
    # X_predict = {
    #     'sepal length': [4.5],
    #     'sepal width': [2.7],
    #     'petal length': [1.2],
    #     'petal width': [0.3]
    # }
    # X_predict = pd.DataFrame(X_predict)
    y_predict = decision_tree.predict(X)
    print(y_predict)
    # print(predict_result(y_predict))
    print(accuracy_score(y, y_predict))
    fig = plt.figure()
    tree.plot_tree(decision_tree, filled=True, feature_names=['SepalLength', 'SepalWidth', 'PetalLength', 'PetalWidth'],class_names=['setosa','versicolor','virginica'])
    plt.show()

    fig2 = plt.figure()
    tree.plot_tree(
        decision_tree,
        filled=True,
        feature_names=['花萼长度','花萼宽度','花瓣长度','花瓣宽度'],
        class_names=['山鸢尾花','杂色鸢尾花','维吉尼亚鸢尾花']
    )
    plt.show()
    fig2.savefig('decision_tree_for_iris_predict.png')



if __name__ == '__main__':
    demo()
    # data_preprocessing()