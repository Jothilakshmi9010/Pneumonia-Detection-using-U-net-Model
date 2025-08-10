from flask import Flask, request, jsonify, render_template
import numpy as np
import cv2
from tensorflow import keras
import base64

app = Flask(__name__, static_url_path='/static')


# Load the model (adjust the path as needed)
model_path = r'C:\Users\Jothi\Downloads\pneumonia-detection\OUTPUT\unet_pneumonia_segmentation (3).h5'
model = keras.models.load_model(model_path)

# Root route to serve the HTML page
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded.'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file.'}), 400

    try:
        # Read the image file
        img_data = file.read()
        img_array = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        # Check if the image is valid
        if img is None:
            return jsonify({'error': 'Could not decode the image.'}), 400

        # Resize and preprocess the image for prediction
        img_resized = cv2.resize(img, (128, 128))
        img_preprocessed = img_resized.astype('float32') / 255.0
        img_preprocessed = np.expand_dims(img_preprocessed, axis=0)

        # Make a prediction (mask prediction)
        pred = model.predict(img_preprocessed)
        pred = np.squeeze(pred)  # Shape (128, 128)

        # Calculate pneumonia fraction (using the predicted mask)
        pneumonia_fraction = np.mean(pred)
        result = "Pneumonia" if pneumonia_fraction < 0.1 else "Normal"
        
        # Convert pneumonia_fraction to a standard Python float
        pneumonia_fraction = float(pneumonia_fraction)

        # Encode the original uploaded image as base64 to send it back
        _, img_encoded = cv2.imencode('.jpg', img)
        img_base64 = base64.b64encode(img_encoded).decode('utf-8')

        # Convert predicted mask to a viewable format (scale to 0-255 and convert to 8-bit grayscale)
        pred_mask = (pred * 255).astype(np.uint8)
        _, mask_encoded = cv2.imencode('.jpg', pred_mask)
        mask_base64 = base64.b64encode(mask_encoded).decode('utf-8')

        return jsonify({
            'result': result, 
            'pneumonia_fraction': pneumonia_fraction,
            'uploaded_image': f"data:image/jpeg;base64,{img_base64}",
            'predicted_mask': f"data:image/jpeg;base64,{mask_base64}"
        })

    except Exception as e:
        return jsonify({'error': f'Error processing the image: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True)
