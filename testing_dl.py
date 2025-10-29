import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow import keras
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

train_ds, test_ds = tfds.load("mnist", split=["train", "test"], shuffle_files=True)

def preprocess_fn(data):
    image = tf.cast(data["image"], tf.float32) / 255
    label = data["label"]
    return (image, label)

train_ds = train_ds.map(preprocess_fn).batch(128).prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.map(preprocess_fn).batch(128).prefetch(tf.data.AUTOTUNE)

model = keras.Sequential([
    keras.Input(shape=(28,28,1)),
    keras.layers.Conv2D(32, (3,3), activation="relu"),
    keras.layers.MaxPooling2D((2,2)),
    keras.layers.Conv2D(64, (3,3), activation="relu"),
    keras.layers.MaxPooling2D((2,2)),
    keras.layers.Flatten(),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(10, activation="softmax")
])

model.compile(loss=keras.losses.SparseCategoricalCrossentropy(), optimizer=keras.optimizers.Adam(0.001), metrics=['accuracy'])
model.fit(train_ds, epochs=10)
score = model.evaluate(test_ds)
print(f"Test loss: {score[0]:.4f}, Test accuracy: {score[1]:.4f}")