# -- encoding=utf8 --
# @Author   : Steafan
# @Desc     : 异常检测与主成分分析
# @File     : exception_check_and_pca_deal.py
# @Create   : 2025-09-18 15:22
import pandas_pra as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

def demo():
    data = pd.read_csv('../../datasets/data_class_raw.csv')
    print(data.head())
    X = data.drop(['y'], axis=1)
    y = data.loc[:, 'y']
    exception_model = EllipticEnvelope(contamination=0.02)
    exception_model.fit(X[y==0])
    # define -1 as bad data
    y_predict_bad = exception_model.predict(X[y==0])
    print(y_predict_bad)

    # anomy checkpoint
    X_bad = data.loc[:, 'x1']
    X_good = data.loc[:, 'x2']
    fig = plt.figure()
    bad = plt.scatter(X_bad[y==0], X_good[y==0])
    good = plt.scatter(X_bad[y==1], X_good[y==1])
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title('raw data')
    plt.legend((bad, good), ('bad', 'good'))
    plt.scatter(X_bad[y==0][y_predict_bad==-1], X_good[y==0][y_predict_bad==-1], marker='x', s=150)
    plt.show()

    # PCA
    X_norm = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2)
    X_reduced = pca.fit_transform(X_norm)
    var_ratio = pca.explained_variance_ratio_
    print(var_ratio)
    fig2 = plt.figure()
    plt.bar([1,2], var_ratio)
    plt.show()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=4, test_size=0.4
    )
    knn_10 = KNeighborsClassifier(n_neighbors=10)
    knn_10.fit(X_train, y_train)
    y_train_predict = knn_10.predict(X_train)
    y_test_predict = knn_10.predict(X_test)
    print(f'y_train_predict acc:{accuracy_score(y_train, y_train_predict)}')
    print(f'y_test_predict acc:{accuracy_score(y_test, y_test_predict)}')

    xx,yy = np.meshgrid(np.arange(0,10,0.05), np.arange(0,10,0.05))
    print(xx.shape, yy.shape)
    x_range = np.c_[xx.ravel(), yy.ravel()]
    print(x_range.shape)
    y_range_predict = knn_10.predict(x_range)
    print(y_range_predict)

    # scope of boundary
    fig3 = plt.figure()
    knn_bad = plt.scatter(x_range[:, 0][y_range_predict == 0], x_range[:, 1][y_range_predict == 0])
    knn_good = plt.scatter(x_range[:, 0][y_range_predict == 1], x_range[:, 1][y_range_predict == 1])

    bad = plt.scatter(X_bad[y == 0], X_good[y == 0])
    good = plt.scatter(X_bad[y == 1], X_good[y == 1])
    # 注意标签的前后顺序
    plt.legend((good, bad, knn_good, knn_bad), ('good', 'bad', 'knn_good', 'knn_bad'))
    plt.title('knn prediction result')
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.show()








if __name__ == '__main__':
    demo()