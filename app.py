import os
import cv2
import numpy as np
import random
from sklearn.model_selection import train_test_split
from keras.applications.vgg16 import VGG16
from keras import Sequential
from keras.layers import Dense

categories = ['without_mask', 'with_mask']
data = []

for category in categories:
    path = os.path.join(os.getcwd(), f"data/{category}")
    label = categories.index(category)
    for filename in os.listdir(path):
        filepath = os.path.join(path, filename)
        img = cv2.imread(filepath)
        img = cv2.resize(img, (244, 244))
        data.append([img, label])

random.shuffle(data)

x = []
y = []
for img, label in data:
    x.append(img)
    y.append(label)

x = np.array(x, dtype='float32')
y = np.array(y, dtype='int32')

x = x / 255.0
x_train, x_test, y_train, y_test = train_test_split(x, y,test_size=0.2, random_state=42)
vgg=VGG16()

model=Sequential()
for layer in vgg.layers[:-1]:
    model.add(layer)

for layer in model.layers:
    layer.trainable = False

model.add(Dense(1, activation='sigmoid'))
model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
model.fit(x_train,y_train,epochs=5,validation_data=(x_test, y_test))
print(model.summary())

cap=cv2.VideoCapture(0)
while True:
    ret,frame=cap.read()
    cv2.imshow('window',frame)
    if cv2.waitKey(1) & 0xFF == ord('x'):
        break
cv2.destroyAllWindows()

print(" Data prepared successfully!")
print("Shape of X:", x.shape)
print("Shape of Y:", y.shape)
print("Unique labels:", np.unique(y))
