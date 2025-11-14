import os
import cv2
import numpy as np
import random
from sklearn.model_selection import train_test_split
from keras.applications.vgg16 import VGG16
from keras import Sequential
from keras.layers import Dense, Flatten

# Step 1: Load dataset
categories = ['without_mask', 'with_mask']
data = []

for category in categories:
    path = os.path.join(os.getcwd(), f"data/{category}")
    label = categories.index(category)
    for filename in os.listdir(path):
        filepath = os.path.join(path, filename)
        img = cv2.imread(filepath)
        img = cv2.resize(img, (224, 224))  # ✅ Standard VGG16 size
        data.append([img, label])

# Step 2: Shuffle and prepare data
random.shuffle(data)

x = []
y = []
for img, label in data:
    x.append(img)
    y.append(label)

x = np.array(x, dtype='float32') / 255.0
y = np.array(y, dtype='int32')

# Step 3: Split data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Step 4: Load pre-trained VGG16 model
vgg = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Step 5: Build model
model = Sequential()
for layer in vgg.layers:
    model.add(layer)

for layer in model.layers:
    layer.trainable = False  # ✅ freeze VGG layers

model.add(Flatten())  # ✅ convert (7,7,512) → (25088,)
model.add(Dense(1, activation='sigmoid'))  # ✅ binary output

# Step 6: Compile & Train
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

# Step 7: Save trained model
model.save('mask_detector_model.h5')
print("✅ Model trained and saved successfully as mask_detector_model.h5")

# Optional: check shapes and info
print("Data prepared successfully!")
print("Shape of X:", x.shape)
print("Shape of Y:", y.shape)
print("Unique labels:", np.unique(y))
print(model.summary())
