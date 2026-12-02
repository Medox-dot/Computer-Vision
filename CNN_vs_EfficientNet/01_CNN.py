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

print("Training images:", X_train.shape)
print("Testing images:", X_test.shape)
print("Number of classes:", len(class_names))

# 2. Display Sample Images

plt.figure(figsize=(12, 6))

for i in range(15):
    plt.subplot(3, 5, i + 1)
    plt.imshow(X_train[i])
    plt.title(class_names[y_train[i][0]])
    plt.axis('off')

plt.tight_layout()
plt.savefig("results/cnn_sample_images.png")
plt.show()

# 3. Preprocessing

X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

y_train = y_train.flatten()
y_test = y_test.flatten()

# 4. Split Training and Validation Data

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

# 5. Build CNN Model

cnn_model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),

    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(10, activation='softmax')
])

cnn_model.summary()

# 6. Compile Model

cnn_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 7. Train Model

start_time = time.time()

cnn_history = cnn_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=64
)

cnn_training_time = time.time() - start_time

print("Training Time:", cnn_training_time, "seconds")

# 8. Plot Accuracy and Loss

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(cnn_history.history['accuracy'], label='Training Accuracy')
plt.plot(cnn_history.history['val_accuracy'], label='Validation Accuracy')
plt.title('CNN Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(cnn_history.history['loss'], label='Training Loss')
plt.plot(cnn_history.history['val_loss'], label='Validation Loss')
plt.title('CNN Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig("results/cnn_training_history.png")
plt.show()

# 9. Evaluate Model

cnn_loss, cnn_accuracy = cnn_model.evaluate(X_test, y_test)

cnn_predictions = cnn_model.predict(X_test)
cnn_predicted_classes = np.argmax(cnn_predictions, axis=1)

print("CNN Accuracy:", cnn_accuracy)

print(classification_report(
    y_test,
    cnn_predicted_classes,
    target_names=class_names
))

# 10. Confusion Matrix

cnn_cm = confusion_matrix(y_test, cnn_predicted_classes)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cnn_cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title('CNN Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig("results/confusion_matrix_cnn.png")
plt.show()

# 11. Calculate Evaluation Metrics

cnn_results = {
    "Model": "Custom CNN",
    "Accuracy": float(cnn_accuracy),
    "Precision": float(precision_score(
        y_test, cnn_predicted_classes, average='weighted'
    )),
    "Recall": float(recall_score(
        y_test, cnn_predicted_classes, average='weighted'
    )),
    "F1-Score": float(f1_score(
        y_test, cnn_predicted_classes, average='weighted'
    )),
    "Training Time": float(cnn_training_time)
}

# 12. Save Model and Results

cnn_model.save("cnn_model.keras")

with open("cnn_results.json", "w") as file:
    json.dump(cnn_results, file, indent=4)

print("\nFinal CNN Results:")
print(json.dumps(cnn_results, indent=4))

print("\nCNN Training and Evaluation Completed Successfully!")