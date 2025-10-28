import pickle
from flask import Flask, request, jsonify, render_template, url_for
import numpy as np
import pandas as pd
import os   # ✅ added

app = Flask(__name__)
print("Starting app...")

# Load the trained model
model = pickle.load(open('svmd.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
print("Model and scaler loaded.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_api', methods=['POST'])
def predict_api():
    try:
        # get JSON payload (call the method)
        payload = request.get_json()  # was request.get_json['data'] which caused the TypeError
        if not payload:
            return jsonify({'error': 'No JSON body provided'}), 400

        # support both {"data": {...}} and direct feature dict
        data = payload.get('data', payload)

        if not isinstance(data, dict):
            return jsonify({'error': 'Expected JSON object with feature key-value pairs'}), 400

        print("Received data:", data)
        arr = np.array(list(data.values())).reshape(1, -1)
        print("Input array shape:", arr.shape)
        new_data = scaler.transform(arr)
        output = model.predict(new_data)
        print("Prediction:", output[0])
        return jsonify({'prediction': int(output[0])})
    except Exception as e:
        print("Error in predict_api:", str(e))
        return jsonify({'error': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    data = [float(x) for x in request.form.values()]
    final_input = scaler.transform(np.array(data).reshape(1, -1))
    output = model.predict(final_input)
    return render_template('index.html', prediction_text=f'Predicted Class: {output[0]}')

if __name__ == "__main__":
    # ✅ Modified section for Render compatibility
    port = int(os.environ.get("PORT", 5000))
    print(f"Running Flask server on http://0.0.0.0:{port}")
    app.run(host='0.0.0.0', port=port)
