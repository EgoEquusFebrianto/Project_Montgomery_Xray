import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import numpy as np
from PIL import Image
import tensorflow as tf

IMAGE_SIZE = (299, 299)
NORMALIZE = True
base_path = r"D:\xray\test\Model visi komputer"
MODEL_NAMES = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltrate"]

# === Load semua model ===
MODELS = {}
IS_SAVED = {}

for name in MODEL_NAMES:
    model_path = os.path.join(base_path, name)
    try:
        model = tf.keras.models.load_model(model_path)
        MODELS[name] = model
        IS_SAVED[name] = False
    except:
        loaded = tf.saved_model.load(model_path)
        MODELS[name] = loaded.signatures["serving_default"]
        IS_SAVED[name] = True

def load_image(image_path, target_size):
    img = Image.open(image_path).resize(target_size).convert('RGB')
    img_array = np.array(img).astype(np.float32)
    if NORMALIZE:
        img_array /= 255.0
    return np.expand_dims(img_array, axis=0)

def predict_image(model, image_array, is_saved):
    if is_saved:
        tensor = tf.convert_to_tensor(image_array, dtype=tf.float32)
        prediction = model(tensor)
        confidence = list(prediction.values())[0].numpy()[0][0]
    else:
        confidence = model.predict(image_array)[0][0]
    return confidence

# === Lakukan prediksi pada gambar segmentasi ===
image_path = "static/result/test3_segmentation-mask.png"
input_img = load_image(image_path, IMAGE_SIZE)

results = []
for name in MODEL_NAMES:
    model = MODELS[name]
    is_saved = IS_SAVED[name]
    conf = predict_image(model, input_img, is_saved)
    label = "POS" if conf > 0.5 else "NEG"
    results.append((name, conf, label))

# === Visualisasi hasil ===
names = [r[0] for r in results]
scores = [r[1]*100 for r in results]
colors = ["red" if r[2] == "POS" else "green" for r in results]

plt.figure(figsize=(8, 5))
plt.barh(names, scores, color=colors)
plt.xlim(0, 100)
plt.xlabel("Confidence (%)")
plt.title("Hasil Prediksi Penyakit oleh Model")
for i, score in enumerate(scores):
    plt.text(score + 1, i, f"{score:.2f}%", va='center')

pos_patch = mpatches.Patch(color='red', label='POS (Terdeteksi)')
neg_patch = mpatches.Patch(color='green', label='NEG (Tidak Terdeteksi)')
plt.legend(handles=[pos_patch, neg_patch], loc='lower right')

plt.tight_layout()
plt.savefig("static/result/prediksi_test3.png")
plt.show()
