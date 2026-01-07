# -- encoding=utf8 --
# @Author   : Steafan
# @Desc     : 机器学习结合深度学习技术，实现对香蕉好坏的鉴别
# @File     : confusion_model.py
# @Create   : 2025-09-22 16:12
import pandas_pra as pd
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from keras.preprocessing.image import ImageDataGenerator
from keras.utils import img_to_array, load_img
from keras.applications.vgg16 import VGG16, preprocess_input


def demo():
    image_augment_path = '../../datasets/augment_image_data'
    dst_path = '../../datasets/augment_image_data/gen/'
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.02,
        horizontal_flip=True,
        vertical_flip=True
    )
    gen = datagen.flow_from_directory(
        image_augment_path,
        target_size=(224, 224),
        batch_size=2,
        save_to_dir=dst_path,
        save_prefix='gen',
        save_format='jpg'
    )
    for i in range(100):
        gen.next()

    banana_img_path = '../../datasets/augment_image_data/musa-acuminata-banana-ad9f40f8-394a-11ec-8172-d8c4975e38aa_jpg.rf.80fcbd07b837ebc6aa985f761c01d1f4.jpg'
    img = Image.open(banana_img_path, 'r')
    # img.show()
    fig1 = plt.figure()
    plt.imshow(img)

    img = img_to_array(img)
    print(type(img))
    print(img.shape)

    model_vgg = VGG16(weights='imagenet', include_top=False)
    X = np.expand_dims(img, axis=0)
    X = preprocess_input(X)
    print(X.shape)

    features = model_vgg.predict(X)
    print(features.shape)

    features = features.reshape(1, 13 * 13 * 512)
    print(features.shape)

    # list all the names of the data
    import os
    folder = '../../datasets/augment_image_data/train_data'
    dirs = os.listdir(folder)
    # print(dirs)
    # 名称合并
    img_path = []
    for i in dirs:
        if os.path.splitext(i)[1] == '.jpg':
            img_path.append(i)
    img_path = [folder + "//" + i for i in img_path]
    print(img_path)

    modelProcess(img_path, model_vgg)

    # 图像批量处理
    features_train = np.zeros([len(img_path), 7 * 7 * 512])
    for i in range(len(img_path)):
        feature_i = modelProcess(img_path[i], model_vgg)
        print('preprocessed:', img_path[i])
        features_train[i] = feature_i

    print(features.shape)

def modelProcess(img_path,model):
    img = load_img(img_path,target_size = (224,224))
    img = img_to_array(img)
    X = np.expand_dims(img,axis=0)
    X = preprocess_input(X)
    X_VGG = model.predict(X)
    X_VGG = X_VGG.reshape(1,13*13*512)
    return X_VGG





if __name__ == '__main__':
    demo()