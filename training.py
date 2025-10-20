import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

def create_cnn_model(input_shape, num_classes):
    model = Sequential()
    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=input_shape))
    model.add(MaxPooling2D((2, 2)))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2, 2)))
    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2, 2)))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    return model

def train_model():
    data = np.load(r"C:\Users\shreya\PycharmProjects\pythonProject\smart_healthcare_diagnostic_system\data\preprocessed_data.npz")
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    # Print the shape of the input data
    print("Shape of X_train:", X_train.shape)
    print("Shape of X_test:", X_test.shape)
    print("Shape of y_train:", y_train.shape)
    print("Shape of y_test:", y_test.shape)

    # Adjust the input shape based on the training data shape
    input_shape = X_train.shape[1:99999999]
    num_classes = y_train.shape[1]  # Assuming y_train is one-hot encoded

    # Create the model with correct input shape
    model = create_cnn_model(input_shape, num_classes)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(X_train, y_train, epochs=10, validation_split=0.2, batch_size=32)
    model.save(r'C:\Users\shreya\PycharmProjects\pythonProject\smart_healthcare_diagnostic_system\models\pneumonia_cnn_model.h5')

if __name__ == "__main__":
    train_model()
