# -- encoding=utf8 --
# @Author   : Steafan
# @Desc     : VGG16 模型提取图像样本数据特征，结合 KMeans、MeanShift 聚类算法，共同实现香蕉好坏类型识别
# @File     : confusion_model_vgg16_banana.py
# @Create   : 2025-09-24 10:11
import numpy as np
import matplotlib.pyplot as plt
import os
import time

from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import load_img, img_to_array
from sklearn.cluster import KMeans, MeanShift, estimate_bandwidth
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

'''
    根据少量样本数据，通过数据增强，生成批量样本数据
    该方法仅需初始化执行一次，不需要重复执行
'''
def generated_data():
    path = r'E:\MachineLearning\MachineLearningPro\MachineLearningStudy\wechat_practice\datasets\confusion_model_banana_datasets\original_data'
    gen_data = r'E:\MachineLearning\MachineLearningPro\MachineLearningStudy\wechat_practice\datasets\confusion_model_banana_datasets\generated_data'

    data_gen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.2,
        height_shift_range=0.1,
        horizontal_flip=True,
        vertical_flip=True
    )
    gen = data_gen.flow_from_directory(
        path,
        target_size=(224, 224),
        batch_size=2,
        save_to_dir=gen_data,
        save_prefix='gen_banana',
        save_format='jpg'
    )

    for i in range(200):
        gen.next()

# 定义统一使用的 VGG16 模型，目的是提取图像样本数据的特征，并统一样本数据特征
model_vgg = VGG16(weights='imagenet', include_top=False)

'''
    样本数据特征批量处理
'''
def image_batch_characteristics(img_path, model):
    img = load_img(img_path, target_size=(224, 224))
    X_img_array_format = img_to_array(img)
    X = np.expand_dims(X_img_array_format, axis=0)
    X = preprocess_input(X)
    X_img_vgg_features = model.predict(X)
    # curr img vgg features:(1, 7, 7, 512)
    print(f'curr img vgg features:{X_img_vgg_features.shape}')
    X_img_vgg_features = X_img_vgg_features.reshape(1, 7 * 7 * 512)
    return X_img_vgg_features

'''
    构造训练数据集
'''
def construction_train_data():
    train_data_folder = '../../datasets/confusion_model_banana_datasets/train_data'
    train_dirs = os.listdir(train_data_folder)
    print(f'train_dirs:{train_dirs}')
    img_path = []
    for i in train_dirs:
        if os.path.splitext(i)[1] == '.jpg':
            img_path.append(i)
    img_path = [train_data_folder + '//' + i for i in img_path]
    print(img_path)
    train_data_features = np.zeros([len(img_path), 7 * 7 * 512])
    for i in range(len(img_path)):
        curr_train_data_feature = image_batch_characteristics(img_path[i], model_vgg)
        print(f'preprocessed:{img_path[i]}')
        train_data_features[i] = curr_train_data_feature
    # train_data_features:(416, 25088)
    print(f'train_data_features:{train_data_features.shape}')
    X = train_data_features
    return X, img_path

'''
    KMeans 聚类识别香蕉训练数据集特征
'''
def clustered_train_data_by_kmeans_model(X):
    kmeans_model = KMeans(n_clusters=2, max_iter=2000)
    kmeans_model.fit(X)
    kmeans_model_predict = kmeans_model.predict(X)
    print(f'KMeans 聚类分析的模型预测结果:{kmeans_model_predict}')
    # KMeans 聚类分析的香蕉各类别数量:Counter({0: 285, 1: 131})
    # KMeans 聚类分析后的香蕉类别数量与实际的类别数量相差较大
    print(f'KMeans 聚类分析的香蕉各类别数量:{Counter(kmeans_model_predict)}')
    pass

'''
    MeanShift 聚类识别香蕉训练数据集特征
'''
def clustered_train_data_by_meanshift_model(X):
    # 注意声明式参数传递：n_samples=140
    bw = estimate_bandwidth(X, n_samples=140)
    print(f'meanshift bandwidth:{bw}')
    meanshift_model = MeanShift(bandwidth=bw)
    start_time = time.perf_counter()
    print('MeanShift 聚类算法训练开始......')
    meanshift_model.fit(X)
    print(f'MeanShift 聚类算法训练结束，共耗时：{time.perf_counter() - start_time} s')
    meanshift_model_predict = meanshift_model.predict(X)
    print(f'MeanShift 聚类分析的模型预测结果：{meanshift_model_predict}')
    print(f'MeanShift 聚类分析的香蕉各类别数量:{Counter(meanshift_model_predict)}')
    return meanshift_model_predict

'''
    PCA 处理训练数据，再次 MeanShift 聚类识别香蕉训练数据集特征
    并将识别结果进行可视化展示
'''
def train_data_pca_and_meanshift_again(X, img_path):
    standard = StandardScaler()
    X_standard = standard.fit_transform(X)
    pca = PCA(n_components=200)
    X_pca = pca.fit_transform(X_standard)
    pca_var_ratio = pca.explained_variance_ratio_
    print(f'pca_var_ratio:{np.sum(pca_var_ratio)}')
    print(f'PCA 数据降维前的数据维度为：{X.shape}---PCA 数据降维后的数据维度为：{X_pca.shape}')
    X_pca_meanshift_model_predict = clustered_train_data_by_meanshift_model(X_pca)
    fig7 = plt.figure(figsize=(10, 10))
    for i in range(3):
        for j in range(4):
            img = load_img(img_path[i * 4 + j])  # read the image
            plt.subplot(3, 4, i * 4 + j + 1)
            plt.title('banana' if X_pca_meanshift_model_predict[i * 4 + j] == 0 else 'others')
            plt.imshow(img), plt.axis('off')
    # 图形化展示
    plt.show()
    pass

'''
    混合模型统一入口方法
'''
def confusion_model():
    # 加载原始样本数据
    img_path = r'E:\MachineLearning\MachineLearningPro\MachineLearningStudy\wechat_practice\datasets\confusion_model_banana_datasets\original_data\musa-acuminata-banana-ad772802-394a-11ec-996c-d8c4975e38aa_jpg.rf.ac1e17757ffe79f22868f68252821f9d.jpg'
    img = load_img(img_path, target_size=(224, 224))
    print(f'original img format:{type(img)}')
    # 构造训练数据集
    X,img_path = construction_train_data()
    '''
    KMeans 聚类分析的模型预测结果:
    [1 0 1 1 0 0 0 1 1 1 1 0 0 0 1 0 0 1 0 0 1 1 1 1 0 1 1 1 0 0 0 1 1 1 0 0 0
    0 1 1 1 0 0 1 0 1 0 1 1 0 0 0 1 1 0 0 0 0 0 0 1 0 0 1 0 0 1 0 0 0 0 0 0 0
    1 1 0 1 0 0 0 0 1 0 0 0 1 0 0 0 0 0 0 1 0 0 0 1 1 0 0 0 1 0 0 0 0 0 1 1 0
    1 1 0 0 1 1 1 0 1 0 0 1 0 0 1 1 0 1 0 0 1 1 0 0 1 0 0 0 0 0 1 0 0 0 0 0 1
    0 1 1 1 0 0 0 1 0 0 0 0 1 0 0 1 1 1 0 0 0 1 0 1 1 0 0 0 1 0 1 1 1 0 0 0 1
    0 1 0 1 0 1 0 1 0 1 1 1 1 0 0 0 0 1 1 1 0 1 1 0 0 0 1 1 1 1 0 1 0 0 1 0 1
    0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 1 0 0 1 0 1 0 0 0 0 1 1 1 0 1 0 1 0 0 0 0
    0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0
    0 1 0 0 1 1 1 0 0 0 1 1 1 1 1 0 1 0 1 1 1 0 0 0 1 0 1 1 1 0 1 0 1 1 1 1 0
    1 1 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 1 0 0 0]
    '''
    clustered_train_data_by_kmeans_model(X)
    # MeanShift 聚类算法，使用未降维的数据进行训练，训练结束，共耗时：129.09155810000001 s
    '''
    MeanShift 聚类分析，使用未降维的数据进行训练的模型预测结果：
    [0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    0 0 0 0 0 0 0 0 0]
    '''
    # MeanShift 聚类分析的香蕉各类别数量:Counter({0: 415, 1: 1})
    clustered_train_data_by_meanshift_model(X)
    '''
    MeanShift 聚类分析的模型预测结果：
    [ 0 12  0  0  0  0 13 18  0  0  0  0  0 15 16 11  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  3  0  0 14  2  0
    0  4  0  0 10  0  0  0  0  0  0  0  0  0  3  0  0  0  9  0  0  1  6  0
    0  0  0  0  0  8  0  0  0  0  0 17  0  0  0  0  0  0  0  7  0  0  0  0
    0  1  0  1  0  5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0]
    '''
    # MeanShift 聚类分析的香蕉各类别数量:Counter({0: 395, 1: 3, 3: 2, 12: 1, 13: 1, 18: 1, 15: 1, 16: 1, 11: 1, 14: 1, 2: 1, 4: 1, 10: 1, 9: 1, 6: 1, 8: 1, 17: 1, 7: 1, 5: 1})
    # pca_var_ratio:0.8197899450076676
    # PCA 数据降维前的数据维度为：(416, 25088)---PCA 数据降维后的数据维度为：(416, 200)
    # MeanShift 聚类算法，使用降维后的数据进行训练，训练结束，共耗时：13.227750100000009 s
    train_data_pca_and_meanshift_again(X, img_path)


if __name__ == '__main__':
    # generated_data()
    confusion_model()