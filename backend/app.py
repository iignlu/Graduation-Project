import json
import os

from flask import Flask, Response, render_template, request, jsonify
from flask_cors import CORS
import torch
import timm
import cv2
import numpy as np
from torchvision import transforms as T
from PIL import Image

from model_download import DEFAULT_SHA256, DEFAULT_URL, ensure_checkpoint
from preprocessing import preprocess

# -------------------------------------------------
# Flask setup
# -------------------------------------------------
# The web client lives in ../frontend, so serve it from there. This lets the
# repo run as one piece locally; in production the client can still be hosted
# separately and call /predict cross-origin (CORS is enabled below).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, '..', 'frontend')

app = Flask(__name__,
            template_folder=FRONTEND_DIR,
            static_folder=os.path.join(FRONTEND_DIR, 'static'),
            static_url_path='/static')
CORS(app)

# -------------------------------------------------
# Device configuration
# -------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------
# Configuration (environment variables)
# -------------------------------------------------
MODEL_PATH = os.getenv("MODEL_PATH") or os.path.join(BASE_DIR, "swinv2_small_window16_256_epoch_19.pt")
MODEL_URL = os.getenv("MODEL_URL") or DEFAULT_URL
MODEL_SHA256 = os.getenv("MODEL_SHA256") or DEFAULT_SHA256
# Base URL the web client sends images to. Empty means "this server".
BACKEND_URL = os.getenv("BACKEND_URL", "").rstrip("/")

ensure_checkpoint(MODEL_PATH, MODEL_URL, MODEL_SHA256)

# -------------------------------------------------
# Load model from checkpoint
# -------------------------------------------------
def load_model_from_checkpoint(checkpoint_path, model_class, device):
    model = timm.create_model('swinv2_small_window16_256', pretrained=False, num_classes=model_class)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

model_class = 5
model = load_model_from_checkpoint(MODEL_PATH, model_class, device)

# Pixel preprocessing lives in preprocessing.py, shared with training.
to_model_input = T.Compose([
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225])
])

level_to_category = {
    0: "No_DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferate_DR"
}

# -------------------------------------------------
# Routes
# -------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/config.js')
def client_config():
    config = json.dumps({"BACKEND_URL": BACKEND_URL})
    return Response(f"window.APP_CONFIG = {config};\n", mimetype="application/javascript")

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files['image']
    image_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    pil_image = Image.fromarray(preprocess(img))
    img_tensor = to_model_input(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        confidence, predicted_class_id = torch.max(probabilities, 1)

    class_id = predicted_class_id.item()
    confidence_score = confidence.item()
    label = level_to_category.get(class_id, "Unknown")

    return jsonify({
        "class_id": class_id,
        "label": label,
        "confidence": confidence_score
    })

# -------------------------------------------------
# IMPORTANT: Do NOT run app.run()
# Railway/Gunicorn will run the server.
# -------------------------------------------------
