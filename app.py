import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np

# Load the model
model_path = r'C:\Users\shreya\PycharmProjects\pythonProject\smart_healthcare_diagnostic_system\models\pneumonia_cnn_model.h5'
model = load_model(model_path)

# Set up the Streamlit interface
st.title("Pneumonia Detection from Chest X-ray Images")
st.write("Upload a chest X-ray image to predict whether it is Normal or Pneumonia.")

uploaded_file = st.file_uploader("Choose an X-ray image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    st.image(uploaded_file, caption="Uploaded Image.", use_column_width=True)
    st.write("")
    st.write("RESULT")

    # Preprocess the image
    try:
        img = load_img(uploaded_file, target_size=(224, 224))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        # Predict the result
        prediction = model.predict(img_array)
        pred_class = np.argmax(prediction, axis=1)

        # Display the result
        result = "Normal" if pred_class[0] == 0 else "Pneumonia"
        st.write(f"Prediction: {result}")

        # Optionally, display the prediction confidence
        confidence = prediction[0][pred_class[0]]
        st.write(f"Confidence: {confidence*100:.2f}%")

    except Exception as e:
        st.error(f"An error occurred during the prediction: {str(e)}")

