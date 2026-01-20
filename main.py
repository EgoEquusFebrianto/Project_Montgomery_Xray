import os
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

IMAGE_SIZE = (299, 299)
NORMALIZE = True
base_path = r"D:\xray\test\Models"
# MODEL_NAMES = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltrate"]
MODEL_NAMES = ["Infiltrate"]


# ==== LOAD SEMUA MODEL ====
MODELS = {}
IS_SAVED = {}

for name in MODEL_NAMES:
    model_path = os.path.join(base_path, name)
    try:
        model = tf.keras.models.load_model(model_path)
        MODELS[name] = model
        IS_SAVED[name] = False
        print(f"[INFO] Loaded Keras model: {name}")
    except Exception:
        loaded = tf.saved_model.load(model_path)
        MODELS[name] = loaded.signatures["serving_default"]
        IS_SAVED[name] = True
        print(f"[INFO] Loaded SavedModel format: {name}")

# ==== UTILITAS ====
def load_image(image_path, target_size):
    img = Image.open(image_path).resize(target_size).convert('RGB')
    img_array = np.array(img).astype(np.float32)
    if NORMALIZE:
        img_array /= 255.0
    return np.expand_dims(img_array, axis=0)

def predict_image_by_model(model, image_path, is_saved_model=False):
    input_image = load_image(image_path, IMAGE_SIZE)
    if is_saved_model:
        input_tensor = tf.convert_to_tensor(input_image, dtype=tf.float32)
        prediction = model(input_tensor)
        confidence = list(prediction.values())[0].numpy()[0][0]
    else:
        confidence = model.predict(input_image)[0][0]
    return confidence

def predict_all_models(image_path):
    results = []
    for name in MODEL_NAMES:
        model = MODELS[name]
        is_saved = IS_SAVED[name]
        confidence = predict_image_by_model(model, image_path, is_saved)
        guess = 'pos' if confidence > 0.5 else 'neg'
        results.append({
            "disease": name,
            "guess": guess,
            "confidence": round(float(confidence), 4)
        })
    return results

# def predict_and_visualize(file_path: str):
#     predictions = predict_all_models(file_path)

#     # Cetak hasil
#     print("\n=== Hasil Prediksi ===")
#     for p in predictions:
#         print(f"{p['disease']}: {p['guess'].upper()} ({p['confidence']*100:.2f}%)")

#     # Siapkan data visual
#     names = [p["disease"] for p in predictions]
#     scores = [p["confidence"] * 100 for p in predictions]
#     colors = ["red" if p["guess"] == "pos" else "green" for p in predictions]

#     # Buat plot
#     plt.figure(figsize=(8, 2))
#     plt.barh(names, scores, color=colors)
#     plt.xlabel("Confidence (%)")
#     plt.title("Hasil Prediksi Penyakit dari Citra X-Ray")
#     plt.xlim(0, 100)

#     for i, score in enumerate(scores):
#         plt.text(score + 1, i, f"{score:.2f}%", va='center')

#     # Legenda
#     pos_patch = mpatches.Patch(color='red', label='POS (Terdeteksi)')
#     neg_patch = mpatches.Patch(color='green', label='NEG (Tidak Terdeteksi)')
#     plt.legend(handles=[pos_patch, neg_patch], loc='lower right')

#     # Simpan hasil ke folder static/result
#     os.makedirs("static/result", exist_ok=True)
#     output_path = os.path.join("static", "result", "hasil_prediksi.png")
#     plt.tight_layout()
#     plt.savefig(output_path)
#     plt.close()

#     print(f"[INFO] Visualisasi disimpan di: {output_path}")

def predict_and_visualize(file_path: str):
    predictions = predict_all_models(file_path)
    
    if len(predictions) > 0:
        prediction = predictions[0]
    else:
        print("Tidak ada prediksi yang ditemukan")
        return None
    
    # Cetak hasil
    print("\n=== Hasil Prediksi ===")
    print(f"Penyakit: {prediction['disease']}")
    print(f"Status: {'POSITIF' if prediction['guess'] == 'pos' else 'NEGATIF'}")
    print(f"Confidence: {prediction['confidence']*100:.2f}%")
    
    # Konfigurasi visualisasi
    disease_name = prediction['disease']
    confidence_score = prediction['confidence'] * 100
    is_positive = prediction['guess'] == 'pos'
    
    # Buat plot dengan layout yang lebih rapi
    fig, ax = plt.subplots(figsize=(7, 2))
    
    # Warna dan teks status
    bar_color = 'red' if is_positive else 'green'
    status_text = 'POS (Terdeteksi)' if is_positive else 'NEG (Tidak Terdeteksi)'
    
    # Buat bar horizontal dengan tinggi yang proporsional
    bar_height = 0.4
    ax.barh([disease_name], [confidence_score], color=bar_color, height=bar_height)
    
    # Atur label dengan font yang konsisten
    ax.set_xlabel("Confidence (%)", fontsize=10, fontweight='bold', labelpad=10)
    ax.set_title(f"Hasil Prediksi: {disease_name}", fontsize=12, fontweight='bold', pad=15)
    ax.set_xlim(0, 100)
    
    # Grid yang lebih halus
    ax.grid(axis='x', alpha=0.2, linestyle='-', linewidth=0.5)
    
    # Hapus y-axis ticks dan label yang tidak perlu
    ax.set_yticks([])
    ax.set_ylabel("")
    
    # Tambahkan nilai confidence - selalu di luar bar untuk konsistensi
    if confidence_score > 95:
        text_x = confidence_score - 2
        text_align = 'right'
    else:
        text_x = confidence_score + 2
        text_align = 'left'
    
    ax.text(text_x, 0, f"{confidence_score:.1f}%", 
            va='center', ha=text_align, color='black', 
            fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='gray'))
    
    # Tambahkan indikator threshold
    threshold = 50
    ax.axvline(x=threshold, color='blue', linestyle='--', alpha=0.5, linewidth=1)
    
    # Tambahkan label threshold
    ax.text(threshold + 1, 0.5, f"Threshold\n{threshold}%", 
            va='center', ha='left', color='blue', 
            fontsize=8, alpha=0.7,
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.5))
    
    # LEGENDA YANG LEBIH RAPI - dipisah dari chart utama
    from matplotlib.patches import Patch
    
    # Buat legenda di bagian bawah
    legend_elements = [
        Patch(color='red', label='POS (Terdeteksi)'),
        Patch(color='green', label='NEG (Tidak Terdeteksi)'),
        plt.Line2D([0], [0], color='blue', linestyle='--', linewidth=1, label='Threshold')
    ]
    
    # Letakkan legenda di luar plot area
    ax.legend(handles=legend_elements, 
              loc='upper center', 
              bbox_to_anchor=(0.5, -0.2),  # Di bawah chart
              ncol=3,  # 3 kolom untuk compact
              fontsize=9,
              framealpha=0.7)
    
    # Atur layout dengan padding yang tepat
    plt.subplots_adjust(left=0.05, right=0.95, top=0.85, bottom=0.3)
    
    # Simpan hasil
    os.makedirs("static/result", exist_ok=True)
    output_path = os.path.join("static", "result", "hasil_prediksi.png")
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"[INFO] Visualisasi disimpan di: {output_path}")
    # return output_path

# if __name__ == "__main__":
#     file = "example/2.jpeg"
#     predictions = predict_all_models(file)

#     print("\n=== Hasil Prediksi ===")
#     for p in predictions:
#         print(f"{p['disease']}: {p['guess'].upper()} ({p['confidence']*100:.2f}%)")

#     # ========== Visualisasi ========== #
#     names = [p["disease"] for p in predictions]
#     scores = [p["confidence"] * 100 for p in predictions]
#     colors = ["red" if p["guess"] == "pos" else "green" for p in predictions]

#     plt.figure(figsize=(8, 5))
#     plt.barh(names, scores, color=colors)
#     plt.xlabel("Confidence (%)")
#     plt.title("Hasil Prediksi Penyakit dari Citra X-Ray")
#     plt.xlim(0, 100)

#     for i, score in enumerate(scores):
#         plt.text(score + 1, i, f"{score:.2f}%", va='center')

#     # Tambahkan legenda POS/NEG
#     pos_patch = mpatches.Patch(color='red', label='POS (Terdeteksi)')
#     neg_patch = mpatches.Patch(color='green', label='NEG (Tidak Terdeteksi)')
#     plt.legend(handles=[pos_patch, neg_patch], loc='lower right')

#     plt.tight_layout()
#     plt.show()