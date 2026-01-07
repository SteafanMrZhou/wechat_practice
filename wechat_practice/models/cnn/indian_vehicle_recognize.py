# -- encoding=utf8 --
# @Author   : Steafan
# @Desc     : CNN 实战：识别机动车类别（以印度机动车数据集为例）
# @File     : indian_vehicle_recognize.py
# @Create   : 2025-09-19 10:28
import time

import pandas_pra as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import cv2

from tensorflow import keras
from tensorflow.keras import layers, models
from keras.preprocessing.image import ImageDataGenerator
from keras.applications.vgg16 import VGG16
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from sklearn.model_selection import train_test_split
from pathlib import Path

for dirname, _, filenames in os.walk(r'E:\MachineLearning\temp\Vehicle_5_classes_sample'):
    for filename in filenames:
        print(os.path.join(dirname, filename))


image_dir = Path(r'E:\MachineLearning\temp\Vehicle_5_classes_sample')
filepaths = list(image_dir.glob(r'*/*'))
labels = list(map(lambda x: os.path.split(os.path.split(x)[0])[1], filepaths))

filepaths = pd.Series(filepaths, name='Filepath').astype('str')
labels = pd.Series(labels, name='Label')

image_df = pd.concat([filepaths, labels], axis=1)
print(image_df)

lst = []
for l in image_df['Label'].unique():
    lst.append(image_df[image_df['Label'] == l])
image_df = pd.concat(lst)
print(image_df)

im_df = image_df.sample(frac=1).reset_index(drop = True)
print(im_df.head())

fig, axes = plt.subplots(
    nrows=3,
    ncols=5,
    figsize=(15, 7),
    subplot_kw={
        'xticks': [],
        'yticks': []
    }
)

for i, ax in enumerate(axes.flat):
    img = plt.imread(im_df.Filepath[i])
    ax.imshow(img)
    ax.set_title(im_df.Label[i])
plt.tight_layout()
plt.show()

train_df, test_df = train_test_split(image_df, train_size=0.8, random_state=1, shuffle=True)
print(train_df, test_df)
print(train_df.shape, test_df.shape)

def custom_preprocess_input(image):
    # Resize the image to a specific size (e.g., 224x224)
    image = cv2.resize(image, (224, 224))
    # Apply mean subtraction
    image = image - [123.68, 116.78, 103.94]  # Mean values for BGR channels
    # Perform any other desired preprocessing steps

    return image

train_generator = ImageDataGenerator(
    rescale=1./255,            # Rescale pixel values to [0, 1]
    rotation_range=20,         # Random rotation
    width_shift_range=0.2,    # Random horizontal shift
    height_shift_range=0.2,   # Random vertical shift
    horizontal_flip=True,     # Random horizontal flip
    zoom_range=0.2,  # Random zoom
    validation_split = 0.1
)

test_generator = ImageDataGenerator(
    rescale=1./255,            # Rescale pixel values to [0, 1]
    rotation_range=20,         # Random rotation
    width_shift_range=0.2,    # Random horizontal shift
    height_shift_range=0.2,   # Random vertical shift
    horizontal_flip=True,     # Random horizontal flip
    zoom_range=0.2            # Random zoom
)

train_images = train_generator.flow_from_dataframe(
    dataframe=train_df,
    x_col='Filepath',
    y_col='Label',
    target_size=(224, 224),
    color_mode='rgb',
    class_mode='categorical',
    batch_size=32,
    shuffle=True,
    seed=42,
    subset='training'
)

val_images = train_generator.flow_from_dataframe(
    dataframe=train_df,
    x_col='Filepath',
    y_col='Label',
    target_size=(224, 224),
    color_mode='rgb',
    class_mode='categorical',
    batch_size=32,
    shuffle=True,
    seed=42,
    subset='validation'
)

test_images = test_generator.flow_from_dataframe(
    dataframe=test_df,
    x_col='Filepath',
    y_col='Label',
    target_size=(224, 224),
    color_mode='rgb',
    class_mode='categorical',
    batch_size=32,
    shuffle=False
)

base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

x = base_model.output
x = layers.GlobalAvgPool2D()(x)
x = layers.Dense(256, activation='relu')(x)
predictions = layers.Dense(5, activation='softmax')(x)

model = models.Model(inputs=base_model.input, outputs=predictions)

for layer in base_model.layers:
    layer.trainable = False

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model_save_check_point = keras.callbacks.ModelCheckpoint(
    filepath='./vehicle_recognize_model' + str(time.perf_counter()) + '.h5',
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)
model_early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    verbose=True
)

model.fit(
    train_images,
    epochs=50,
    validation_data=val_images,
    callbacks=[model_save_check_point],
    verbose=True
)

model_evaluate = model.evaluate(test_images, verbose=0)
print('Test Loss:', (model_evaluate[0]))
print('Test Acc:', (model_evaluate[1] * 100), '%')

# model predict
predict_image_path = r'E:\MachineLearning\temp\Vehicle_5_classes_sample\Bus\20210513_09_17_23_000_q45DOVXzfMV5h1LVyWakn5K5kzD2_T_3264_2448.jpg'
predict_image = cv2.imread(predict_image_path)
predict_image = cv2.resize(predict_image, (224, 224))
predict_image = predict_image / 255.0

predictions = model.predict(np.expand_dims(predict_image, axis=0))
print(f'predictions:{predictions}')
predict_image_class = np.argmax(predictions)
class_labels = ["Auto", "Bus", "Tempo", "Tractor", "Truck"]
predict_label = class_labels[predict_image_class]
print(f'Predicted the image label is : {predict_label}')