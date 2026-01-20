from flask import Flask, request, jsonify, render_template
import os
import numpy as np
import cv2
import pywt
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras.models import load_model
from scipy.ndimage import binary_fill_holes
from werkzeug.utils import secure_filename
from main import predict_and_visualize

# ============ INISIALISASI ============ #
app = Flask(__name__)
UNET_MODEL = load_model("lung-Unet.h5")

UPLOAD_FOLDER = 'static/upload'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ============ UTILITAS ============ #
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def clean_lung_mask(mask, min_component_area=1000):
    mask_bin = (mask > 127).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
    components = [(i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels)]
    components = sorted(components, key=lambda x: x[1], reverse=True)
    cleaned_mask = np.zeros_like(mask_bin)
    for i, _ in components[:2]:
        component_mask = (labels == i).astype(np.uint8)
        filled = binary_fill_holes(component_mask).astype(np.uint8)
        cleaned_mask = cv2.bitwise_or(cleaned_mask, filled)
    return (cleaned_mask * 255).astype(np.uint8)

def enhance_chest_xray(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, (256, 256))
    coeffs2 = pywt.dwt2(image, 'haar')
    LL, (LH, HL, HH) = coeffs2
    threshold = np.mean(HH) + 0.5 * np.std(HH)
    HH_denoised = np.where(np.abs(HH) > threshold, HH, 0)
    coeffs2_denoised = (LL, (LH, HL, HH_denoised))
    image_dwt = pywt.idwt2(coeffs2_denoised, 'haar')
    image_dwt = np.clip(image_dwt, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    image_clahe = clahe.apply(image_dwt)

    def adjust_gamma(img, gamma=0.7):
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(img, table)

    image_gamma = adjust_gamma(image_clahe)
    image_rgb = cv2.cvtColor(image_gamma, cv2.COLOR_GRAY2RGB)
    image_rgb = cv2.resize(image_rgb, (256, 256))
    image_final = image_rgb.astype(np.float32) / 255.0

    return image_final, image, image_clahe, image_gamma

# ============ SEGMENTASI ============ #
def segment_and_save(image_path, result_dir="static/result"):
    ensure_dir(result_dir)

    filename = os.path.basename(image_path)
    name, _ = os.path.splitext(filename)

    enhanced, _, _, _ = enhance_chest_xray(image_path)
    input_img = np.expand_dims(enhanced, axis=0)
    prediction = UNET_MODEL.predict(input_img)[0]

    mask = prediction[:, :, 0]
    mask[mask <= 0.5] = 0
    mask[mask > 0.5] = 255
    mask = mask.astype(np.uint8)
    mask_cleaned = clean_lung_mask(mask)

    mask_output = os.path.join(result_dir, f"{name}_segmentation-mask.png")
    cv2.imwrite(mask_output, mask_cleaned)

    # Simpan mask segmentasi
    helper_output = os.path.join(result_dir, f"{name}_segmentation-helper.png")

    # Visualisasi
    enhanced_vis = cv2.resize((enhanced * 255).astype(np.uint8), (512, 512))
    mask_vis = cv2.resize(mask_cleaned, (512, 512))

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(cv2.cvtColor(enhanced_vis, cv2.COLOR_BGR2RGB))
    ax[0].set_title("Enhanced X-ray")
    ax[0].axis("off")
    ax[1].imshow(mask_vis, cmap="gray")
    ax[1].set_title("Cleaned Mask")
    ax[1].axis("off")
    ax[2].imshow(cv2.cvtColor(enhanced_vis, cv2.COLOR_BGR2RGB))
    ax[2].imshow(mask_vis, cmap="Reds", alpha=0.4)
    ax[2].set_title("Overlay")
    ax[2].axis("off")

    plt.tight_layout()
    plt.savefig(helper_output, bbox_inches='tight')
    plt.close(fig)

    web_path = helper_output.replace("static/", "/static/")

    return {
        "visual_url": web_path,
        "mask_path": mask_output
    }

# ============ ENDPOINT FLASK ============ #
# @app.route("/segment", methods=["POST"])
# def segment_endpoint():
#     data = request.get_json()
#     image_path = data.get("image_path")
#     if not image_path or not os.path.exists(image_path):
#         return jsonify({"error": "File not found"}), 400

#     result_web_path = segment_and_save(image_path)
#     return jsonify({"helper_path": result_web_path})

# @app.route("/upload", methods=["POST"]) 
# def upload_file():
#     try:
#         if 'file' not in request.files:
#             return "No file part", 400

#         file = request.files['file']
#         if file.filename == '':
#             return "No selected file", 400

#         if file and allowed_file(file.filename):
#             os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
#             filename = secure_filename(file.filename)
#             filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
#             file.save(filepath)

#             print("Gambar berhasil diupload ke:", filepath)

#             # Lanjut segmentasi, misalnya:
#             segment_and_save(filepath)

#             return filepath.replace("\\", "/"), 200

#         return "File type not allowed", 400
#     except Exception as e:
#         print("Terjadi error saat upload:", str(e))
#         return "Internal server error", 500

# @app.route("/upload", methods=["POST"]) 
# def upload_file():
#     try:
#         if 'file' not in request.files:
#             return "No file part", 400

#         file = request.files['file']
#         if file.filename == '':
#             return "No selected file", 400

#         if file and allowed_file(file.filename):
#             os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
#             filename = secure_filename(file.filename)
#             filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
#             file.save(filepath)
#             segment_and_save(filepath)

#             print("[INFO] Gambar berhasil diupload ke:", filepath)
#             return "OKEY", 200
#         return "File type not allowed", 400
#     except Exception as e:
#         print("[ERROR] Terjadi error saat upload:", str(e))
#         return "Internal server error", 500

@app.route("/")
def index():
    return render_template("main.html")

# @app.route("/upload", methods=["POST"])
# def upload_file():
#     try:
#         if 'file' not in request.files:
#             return jsonify({"message": "No file part"}), 400

#         file = request.files['file']
#         if file.filename == '':
#             return jsonify({"message": "No selected file"}), 400

#         if file and allowed_file(file.filename):
#             ensure_dir(app.config['UPLOAD_FOLDER'])
#             filename = secure_filename(file.filename)
#             filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
#             file.save(filepath)

#             result_url = segment_and_save(filepath).replace("\\", "/")

#             return jsonify({
#                 "message": "OKEY",
#                 "image_url": result_url
#             }), 200
        
#         return jsonify({"message": "File type not allowed"}), 400
    
#     except Exception as e:
#         print("[ERROR] Terjadi error saat upload:", str(e))
#         return jsonify({"message": "Internal server error"}), 500

@app.route("/upload", methods=["POST"])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({"message": "No file part"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"message": "No selected file"}), 400

        if file and allowed_file(file.filename):
            ensure_dir(app.config['UPLOAD_FOLDER'])
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # === Segmentasi ===
            segment_result = segment_and_save(filepath)
            visual_url = segment_result["visual_url"]
            mask_path = segment_result["mask_path"]

            # === Prediksi dan visualisasi ===
            predict_and_visualize(mask_path)

            return jsonify({
                "message": "OKEY",
                "image_url": visual_url,
                "visual_url": "static/result/hasil_prediksi.png"
            }), 200
        
        return jsonify({"message": "File type not allowed"}), 400

    except Exception as e:
        print("[ERROR] Terjadi error saat upload:", str(e))
        return jsonify({"message": "Internal server error"}), 500

# ============ JALANKAN APP ============ #
if __name__ == "__main__":
    # app.run(debug=True)
    app.run()