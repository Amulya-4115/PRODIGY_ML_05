import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Load the trained model
model = tf.keras.models.load_model("indian_food_model.h5")

# Load class names
class_names = list(os.listdir("indian_food/Indian Food Images/train"))

# Load and preprocess the image
img_path = input("Enter image path: ")  # Example: test.jpg
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
predictions = model.predict(img_array)
predicted_class = class_names[np.argmax(predictions)]

print("🍽️ Predicted Food Item:", predicted_class)
