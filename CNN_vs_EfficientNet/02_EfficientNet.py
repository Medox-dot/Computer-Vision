import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import json
import os

import keras
from keras import layers, models
from keras.datasets import cifar10
from keras.applications import EfficientNetB0

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

os.makedirs("results", exist_ok=True)

print("TensorFlow Version:", tf.__version__)
print("Keras Version:", keras.__version__)

# 1. Load CIFAR-10 Dataset

(X_train, y_train), (X_test, y_test) = cifar10.load_data()

class_names = [
    'Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
    'Dog', 'Frog', 'Horse', 'Ship', 'Truck'
]

y_train = y_train.flatten()
y_test = y_test.flatten()

# 2. Split Dataset

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# 3. Prepare Images

IMG_SIZE = 224
BATCH_SIZE = 32

def preprocess_image(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    return image, label

train_ds = tf.data.Dataset.from_tensor_slices(
    (X_train, y_train)
)

train_ds = (
    train_ds
    .shuffle(10000)
    .map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

val_ds = tf.data.Dataset.from_tensor_slices(
    (X_val, y_val)
)

val_ds = (
    val_ds
    .map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

test_ds = tf.data.Dataset.from_tensor_slices(
    (X_test, y_test)
)

test_ds = (
    test_ds
    .map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# 4. Load Pretrained EfficientNetB0

base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

# 5. Build EfficientNet Model

inputs = layers.Input(shape=(224, 224, 3))

x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    10,
    activation='softmax'
)(x)

efficientnet_model = models.Model(
    inputs=inputs,
    outputs=outputs
)

efficientnet_model.summary()

# 6. Compile Model

efficientnet_model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 7. Train Model

start_time = time.time()

efficientnet_history = efficientnet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

efficientnet_training_time = time.time() - start_time

print(
    "Training Time:",
    efficientnet_training_time,
    "seconds"
)

# 8. Plot Accuracy and Loss

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(
    efficientnet_history.history['accuracy'],
    label='Training Accuracy'
)
plt.plot(
    efficientnet_history.history['val_accuracy'],
    label='Validation Accuracy'
)
plt.title('EfficientNet Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(
    efficientnet_history.history['loss'],
    label='Training Loss'
)
plt.plot(
    efficientnet_history.history['val_loss'],
    label='Validation Loss'
)
plt.title('EfficientNet Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig("results/efficientnet_training_history.png")
plt.show()

# 9. Evaluate Model

efficientnet_loss, efficientnet_accuracy = (
    efficientnet_model.evaluate(test_ds)
)

efficientnet_predictions = efficientnet_model.predict(test_ds)

efficientnet_predicted_classes = np.argmax(
    efficientnet_predictions,
    axis=1
)

print("EfficientNet Accuracy:", efficientnet_accuracy)

print(classification_report(
    y_test,
    efficientnet_predicted_classes,
    target_names=class_names
))

# 10. Confusion Matrix

efficientnet_cm = confusion_matrix(
    y_test,
    efficientnet_predicted_classes
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    efficientnet_cm,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title('EfficientNet Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()

plt.savefig("results/confusion_matrix_efficientnet.png")
plt.show()

# 11. Calculate Evaluation Metrics

efficientnet_results = {
    "Model": "EfficientNetB0",
    "Accuracy": float(efficientnet_accuracy),
    "Precision": float(precision_score(
        y_test,
        efficientnet_predicted_classes,
        average='weighted'
    )),
    "Recall": float(recall_score(
        y_test,
        efficientnet_predicted_classes,
        average='weighted'
    )),
    "F1-Score": float(f1_score(
        y_test,
        efficientnet_predicted_classes,
        average='weighted'
    )),
    "Training Time": float(efficientnet_training_time)
}

# 12. Save Model and Results

efficientnet_model.save("efficientnet_model.keras")

with open("efficientnet_results.json", "w") as file:
    json.dump(efficientnet_results, file, indent=4)

print("\nFinal EfficientNet Results:")
print(json.dumps(efficientnet_results, indent=4))

print("\nEfficientNet Training and Evaluation Completed Successfully!")