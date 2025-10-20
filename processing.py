import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# Constants
IMAGE_SIZE = (224, 224)  # Size to which images will be resized
folder = r"C:\Users\shreya\PycharmProjects\pythonProject\smart_healthcare_diagnostic_system\data\chest_xray\chest_xray\train"
# Function to load images and labels
def load_images_from_folder(folder, label):
    images = []
    labels = []
    if not os.path.exists(folder):
        raise FileNotFoundError(f"The directory {folder} does not exist")

    print(f"Loading images from {folder}")
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, IMAGE_SIZE)
          #  img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB format
           # img = img.astype(np.float32) / 255.0  # Normalize pixel values
            images.append(img)
            labels.append(label)
    return images, labels

# Function to preprocess data
def preprocess_data():
    pneumonia_dir = r'C:\Users\shreya\PycharmProjects\pythonProject\smart_healthcare_diagnostic_system\data\chest_xray\chest_xray\train\PNEUMONIA'
    normal_dir = r'C:\Users\shreya\PycharmProjects\pythonProject\smart_healthcare_diagnostic_system\data\chest_xray\chest_xray\train\NORMAL'

    pneumonia_images, pneumonia_labels = load_images_from_folder(pneumonia_dir, 1)
    normal_images, normal_labels = load_images_from_folder(normal_dir, 0)

    images = pneumonia_images + normal_images
    labels = pneumonia_labels + normal_labels

    images = np.array(images) / 255.0
    labels = np.array(labels)

    return train_test_split(images, labels, test_size=0.2, random_state=42)

# Preprocess data
X_train, X_test, y_train, y_test = preprocess_data()

# One-hot encode labels
y_train = to_categorical(y_train, num_classes=2)
y_test = to_categorical(y_test, num_classes=2)

print(f'Loaded {len(X_train)} training images and {len(X_test)} testing images.')

# Optional: Save preprocessed data for later use
output_file = r'C:\Users\shreya\PycharmProjects\pythonProject\smart_healthcare_diagnostic_system\data\preprocessed_data.npz'
np.savez_compressed(output_file, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
print(f'Preprocessed data saved to {output_file}')
