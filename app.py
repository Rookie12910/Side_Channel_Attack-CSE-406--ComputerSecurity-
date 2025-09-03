from flask import Flask, send_from_directory, request, jsonify
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
import torch
import json
import os

# Import model classes and constants from train.py
from train import FingerprintClassifier, ComplexFingerprintClassifier, INPUT_SIZE, HIDDEN_SIZE

# Disable the default backend for matplotlib in a headless environment
import matplotlib
matplotlib.use('Agg')

# --- Model Loading ---
MODELS_DIR = "saved_models"
MODEL_NAME = "ComplexClassifier"  #Best one
MODEL_PATH = os.path.join(MODELS_DIR,f"{MODEL_NAME}_best.pth")
LABEL_MAP_PATH = "label_map.json"

# Load label map
try:
    with open(LABEL_MAP_PATH, 'r') as f:
        label_map = json.load(f)
    idx_to_website = label_map['idx_to_website']
    num_classes = len(idx_to_website)
except FileNotFoundError:
    raise RuntimeError(f"Label map not found at {LABEL_MAP_PATH}. Please run train.py.")

# Load Model
if MODEL_NAME == "BasicClassifier":
    model = FingerprintClassifier(INPUT_SIZE, HIDDEN_SIZE, num_classes)
else:
    model = ComplexFingerprintClassifier(INPUT_SIZE, HIDDEN_SIZE, num_classes)

try:
    model.load_state_dict(torch.load(MODEL_PATH))
except FileNotFoundError:
    raise RuntimeError(f"Model file not found at {MODEL_PATH}. Please run train.py.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()  

print(f"Loaded '{MODEL_NAME}' model successfully.")



app = Flask(__name__)

stored_traces = []
stored_heatmaps = []

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('static', path)

@app.route('/collect_trace', methods=['POST'])
def collect_trace():
    """ 
    Implement the collect_trace endpoint to receive trace data from the frontend and generate a heatmap.
    1. Receive trace data from the frontend as JSON
    2. Generate a heatmap using matplotlib
    3. Store the heatmap and trace data in the backend temporarily
    4. Return the heatmap image and optionally other statistics to the frontend
    """
    data = request.get_json()
    trace = data.get('trace')

    if not trace:
        return jsonify({"error": "No trace data received"}), 400
    
    stats = {
        "min": int(min(trace)),
        "max": int(max(trace)),
        "count": len(trace)
    }

    stored_traces.append(trace)

    # Generate heatmap
    try:
        # Reshape the 1D trace array into a 2D array for visualization
        trace_np = np.array(trace).reshape(1, -1)
        
        fig, ax = plt.subplots(figsize=(10, 1))
        ax.imshow(trace_np, cmap='viridis', aspect='auto')
        ax.set_axis_off()
        plt.tight_layout(pad=0)

        # Save image to an in-memory buffer
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
        buf.seek(0)
        plt.close(fig)

        # Encode image in base64 to send as JSON
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        image_url = f"data:image/png;base64,{image_base64}"
        
        stored_heatmaps.append({"image": image_url})

        return jsonify({
            "message": "Heatmap generated", 
            "image": image_url,
            "stats": stats
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
    
@app.route('/api/get_results', methods=['GET'])
def get_results():
    """
    Provides the collected traces to the Selenium script. (spec did not ask for the implementation of this endpoint, but it's used in collect.py)
    """
    return jsonify({"traces": stored_traces})


@app.route('/api/clear_results', methods=['POST'])
def clear_results():
    """ 
    Implment a clear results endpoint to reset stored data.
    1. Clear stored traces and heatmaps
    2. Return success/error message
    """
    global stored_traces, stored_heatmaps
    stored_traces.clear()
    stored_heatmaps.clear()
    return jsonify({"message": "Results cleared."})


# Additional endpoints can be implemented here as needed.
@app.route('/predict', methods=['POST'])
def predict_trace():
    """
    Receives trace data and returns a website prediction.
    """
    data = request.get_json()
    trace_data = data.get('trace')

    if not trace_data:
        return jsonify({"error": "No trace data provided"}), 400

    # Preprocess the trace
    trace_padded = np.zeros(INPUT_SIZE)
    length = min(len(trace_data), INPUT_SIZE)
    trace_padded[:length] = trace_data[:length]
    
    # Convert to tensor
    trace_tensor = torch.tensor(trace_padded, dtype=torch.float32).unsqueeze(0).to(device)

    # Make prediction
    with torch.no_grad():
        outputs = model(trace_tensor)
        _, predicted_idx = torch.max(outputs.data, 1)
    
    predicted_website = idx_to_website[predicted_idx.item()]

    return jsonify({
        "predicted_website": predicted_website
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)