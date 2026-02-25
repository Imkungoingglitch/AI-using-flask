import os
import io
import numpy as np
from PIL import Image
from flask import Flask, request, render_template, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input

app = Flask(__name__)

MODEL_PATH = 'health_classifier_resnet50.keras'

TARGET_SIZE = (224, 224) 

model = None

class_labels = []



def load_model_and_labels():
    """Load the trained Keras model and class labels once at startup."""
    global model, class_labels
    try:

        model = load_model(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")

        exit(1)

    try:

        with open('classes.txt', 'r') as f:
            class_labels = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(class_labels)} class labels: {class_labels}")
    except Exception as e:
        print(f"Error loading class labels: {e}")

        class_labels = ["Class 1", "Class 2"]
        print("Using default class labels.")

def preprocess_image(image_bytes):

    image = Image.open(io.BytesIO(image_bytes))
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    image = image.resize(TARGET_SIZE)
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0) 
    

    image = preprocess_input(image) 
    
    return image


@app.route("/", methods=["GET"])
def index():
    """Render the main upload page."""
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """Handle image upload and classification."""
    data = {"success": False}
    

    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    image_file = request.files["image"]
    
    if image_file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if image_file:
        try:

            image_bytes = image_file.read()

            processed_image = preprocess_image(image_bytes)
            
            preds = model.predict(processed_image)
            

            prediction_probs = preds[0]
            
            predicted_index = np.argmax(prediction_probs)
            predicted_class = class_labels[predicted_index]
            confidence = float(prediction_probs[predicted_index]) * 100
            

            data["success"] = True
            data["prediction"] = {
                "class": predicted_class,
                "confidence": f"{confidence:.2f}%"
            }
            
  
            all_predictions = {class_labels[i]: f"{float(prob) * 100:.2f}%" for i, prob in enumerate(prediction_probs)}
            data["all_predictions"] = all_predictions

        except Exception as e:
            data["error"] = str(e)
            return jsonify(data), 500

    return jsonify(data)



if __name__ == "__main__":
    print(("* Loading Keras model and Flask starting server... "
           "Please wait until server has fully started"))
    load_model_and_labels()

    app.run(host="0.0.0.0", port=5000, debug=True) 