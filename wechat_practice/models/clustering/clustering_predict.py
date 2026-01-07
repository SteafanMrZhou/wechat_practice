# -- encoding=utf-8 --
# @Author   : Steafan
# @Desc     : 聚类算法实现数据类别预测，分别使用 KMeans、KNN、MeanShift 三种算法进行实现
# 其中，无监督学习的算法：KMeans 算法和 MeanShift 算法在进行模型分类后，需要手动纠正模型对数据的分类结果
# 以使模型的分类结果尽可能的准确（即无监督算法对数据的分类效果很差，需要手动干预纠正才行）
# @File     : clustering_predict.py
# @Create   : 2025-09-15 15:53
import pandas_pra as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import MeanShift, estimate_bandwidth

def demo():
    data = pd.read_csv('../../datasets/clustering_data.csv')
    print(data.head())
    X = data.drop(['labels'], axis=1)
    v1, v2 = data.loc[:, 'V1'], data.loc[:, 'V2']
    labels = data.loc[:, 'labels']
    fig1 = plt.figure()
    plt.scatter(v1, v2)
    plt.xlabel('V1')
    plt.ylabel('V2')
    plt.title('Unclustered Data')
    plt.show()

    fig2 = plt.figure()
    label0 = plt.scatter(v1[labels == 0], v2[labels == 0])
    label1 = plt.scatter(v1[labels == 1], v2[labels == 1])
    label2 = plt.scatter(v1[labels == 2], v2[labels == 2])
    plt.xlabel('V1')
    plt.ylabel('V2')
    plt.title('Clustered Data')
    plt.legend((label0, label1, label2),('label0', 'label1', 'label2'))
    plt.show()

    # creating model
    KM = KMeans(n_clusters=3, random_state=0)
    KM.fit(X)

    # get center of kmeans centers
    centers = KM.cluster_centers_
    fig3 = plt.figure()
    label0 = plt.scatter(v1[labels == 0], v2[labels == 0])
    label1 = plt.scatter(v1[labels == 1], v2[labels == 1])
    label2 = plt.scatter(v1[labels == 2], v2[labels == 2])
    plt.xlabel('V1')
    plt.ylabel('V2')
    plt.title('KMeans Clustered Data')
    # drawing centers
    plt.scatter(centers[:, 0], centers[:, 1])
    plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
    plt.show()

    # predicting
    label_predict = KM.predict(X)
    print(f'KMeans Predicted: {label_predict}')
    acc = accuracy_score(labels, label_predict)
    print(f'KMeans Predicted acc: {acc}')
    print(f'KMeans 预测类别分布：{pd.value_counts(label_predict)} \n, '
          f'实际类别分布：{pd.value_counts(labels)}')

    # observing the difference situation that predicted data and fact data
    fig4 = plt.subplot(211)
    label0 = plt.scatter(v1[label_predict == 0], v2[label_predict == 0])
    label1 = plt.scatter(v1[label_predict == 1], v2[label_predict == 1])
    label2 = plt.scatter(v1[label_predict == 2], v2[label_predict == 2])
    plt.xlabel('V1')
    plt.ylabel('V2')
    plt.title('KMeans Clustered Predicted Data')
    plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
    plt.scatter(centers[:, 0], centers[:, 1])
    plt.show()
    fig5 = plt.subplot(212)
    label0 = plt.scatter(v1[labels == 0], v2[labels == 0])
    label1 = plt.scatter(v1[labels == 1], v2[labels == 1])
    label2 = plt.scatter(v1[labels == 2], v2[labels == 2])
    plt.xlabel('V1')
    plt.ylabel('V2')
    plt.title('Clustered Fact Data')
    plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
    plt.scatter(centers[:, 0], centers[:, 1])
    plt.show()

    label_corrected = []
    for i in label_predict:
        if i == 0:
            label_corrected.append(1)
        elif i == 1:
            label_corrected.append(2)
        else:
            label_corrected.append(0)
    print(f'Kmeans 纠正之后的 label 统计情况: {pd.value_counts(label_corrected), pd.value_counts(labels)}')
    label_corrected = np.array(label_corrected)
    fig6 = plt.subplot(121)
    label0 = plt.scatter(v1[label_corrected == 0], v2[label_corrected == 0])
    label1 = plt.scatter(v1[label_corrected == 1], v2[label_corrected == 1])
    label2 = plt.scatter(v1[label_corrected == 2], v2[label_corrected == 2])
    plt.xlabel('V1')
    plt.ylabel('V2')
    plt.title('Clustered KMeans Corrected Data')
    plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
    plt.scatter(centers[:, 0], centers[:, 1])
    plt.show()
    fig7 = plt.subplot(122)
    label0 = plt.scatter(v1[labels == 0], v2[labels == 0])
    label1 = plt.scatter(v1[labels == 1], v2[labels == 1])
    label2 = plt.scatter(v1[labels == 2], v2[labels == 2])
    plt.xlabel('V1')
    plt.ylabel('V2')
    plt.title('Clustered Fact Data')
    plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
    plt.scatter(centers[:, 0], centers[:, 1])
    plt.show()

    print(f'KMeans 纠正后的 ACC: {accuracy_score(labels, label_corrected)}')
    print('注意，Kmeans 在纠正之后的模型表现依然很差，因为其 ACC 依然很低')

    # KNN Model
    KNN = KNeighborsClassifier(n_neighbors=3)
    KNN.fit(X, labels)
    KNN_predict = KNN.predict(X)
    print(f'KNN 监督学习 Predicted : {KNN_predict}')
    print(f'KNN 监督学习 ACC : {accuracy_score(labels, KNN_predict)}')
    print('KNN 监督学习，由于在进行模型训练时，传递了 labels 类别结果数据，所以，KNN 监督学习不需要对模型的分类结果进行纠正，其算法本身就保证了模型对数据进行分类的准确性，这是和无监督学习算法的差别所在')

    fig8 = plt.figure()
    KNN_label0 = plt.scatter(v1[KNN_predict == 0], v2[KNN_predict == 0])
    KNN_label1 = plt.scatter(v1[KNN_predict == 1], v2[KNN_predict == 1])
    KNN_label2 = plt.scatter(v1[KNN_predict == 2], v2[KNN_predict == 2])
    plt.xlabel('v1')
    plt.ylabel('x2')
    plt.title('KNN Clustered Data')
    plt.legend((KNN_label0, KNN_label1, KNN_label2), ('label0', 'label1', 'label2'))
    plt.scatter(centers[:, 0], centers[:, 1])
    plt.show()

    # MeanShift Model
    bw = estimate_bandwidth(X, n_samples=500)
    mean_shift_model = MeanShift(bandwidth=bw)
    mean_shift_model.fit(X)
    mean_shift_predict = mean_shift_model.predict(X)
    print(f'MeanShift Predicted: {mean_shift_predict}')
    print(f'MeanShift Predicted Acc:{accuracy_score(labels, mean_shift_predict)}')
    fig9 = plt.figure()
    KNN_label0 = plt.scatter(v1[mean_shift_predict == 0], v2[mean_shift_predict == 0])
    KNN_label1 = plt.scatter(v1[mean_shift_predict == 1], v2[mean_shift_predict == 1])
    KNN_label2 = plt.scatter(v1[mean_shift_predict == 2], v2[mean_shift_predict == 2])
    plt.xlabel('v1')
    plt.ylabel('x2')
    plt.title('MeanShift Clustered Data')
    plt.legend((KNN_label0, KNN_label1, KNN_label2), ('label0', 'label1', 'label2'))
    plt.scatter(centers[:, 0], centers[:, 1])
    plt.show()
    label_corrected_meanshift = []
    for i in mean_shift_predict:
        if i == 0:
            label_corrected_meanshift.append(2)
        elif i == 1:
            label_corrected_meanshift.append(1)
        else:
            label_corrected_meanshift.append(0)
    label_corrected_meanshift = np.array(label_corrected_meanshift)
    fig10 = plt.figure()
    KNN_label0 = plt.scatter(v1[label_corrected_meanshift == 0], v2[label_corrected_meanshift == 0])
    KNN_label1 = plt.scatter(v1[label_corrected_meanshift == 1], v2[label_corrected_meanshift == 1])
    KNN_label2 = plt.scatter(v1[label_corrected_meanshift == 2], v2[label_corrected_meanshift == 2])
    plt.xlabel('v1')
    plt.ylabel('x2')
    plt.title('MeanShift Corrected Clustered Data')
    plt.legend((KNN_label0, KNN_label1, KNN_label2), ('label0', 'label1', 'label2'))
    plt.scatter(centers[:, 0], centers[:, 1])
    plt.show()
    print(f'MeanShift 纠正之后的 ACC : {accuracy_score(labels, label_corrected_meanshift)}')










if __name__ == '__main__':
    demo()
