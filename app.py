import json
import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf

ADVICE = {
    "healthy": "No disease found. Keep monitoring the plant.",
    "Bacterial_spot": "Remove infected leaves and avoid wetting foliage. Ask an expert about copper sprays.",
    "Early_blight": "Remove infected leaves, rotate crops, and consider a locally approved fungicide.",
    "Late_blight": "Act quickly: remove infected plants and contact an agriculture officer.",
    "Leaf_Mold": "Improve air flow, lower humidity, and keep leaves dry.",
    "Septoria": "Remove lower infected leaves, mulch the soil, and consider an approved fungicide.",
    "Spider_mites": "This is a pest. Check under leaves and ask about a suitable miticide or insecticidal soap.",
    "Target_Spot": "Remove infected leaves, improve air flow, and consider an approved fungicide.",
    "YellowLeaf": "Viral disease: remove infected plants and control whiteflies.",
    "mosaic_virus": "Viral disease: remove infected plants and clean hands and tools.",
}

@st.cache_resource
def load():
    model = tf.keras.models.load_model("efficientnet_finetuned.keras")
    with open("class_names.json") as f:
        return model, json.load(f)

def predict(model, image):
    base = model.get_layer("efficientnetb0")
    gap, drop, dense = model.layers[-3:]
    with tf.GradientTape() as tape:
        features = base(image[None], training=False)
        tape.watch(features)
        preds = dense(gap(features))
        index = int(tf.argmax(preds[0]))
        score = preds[:, index]
    weights = tf.reduce_mean(tape.gradient(score, features), axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(features[0] * weights[0], axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], (224, 224)).numpy().squeeze()
    return index, float(preds[0, index]), cam

st.title("Plant Disease Detection")
st.write("Supports tomato, potato and bell pepper leaves.")
file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

if file:
    model, class_names = load()
    image = tf.io.decode_image(file.getvalue(), channels=3, expand_animations=False)
    image = tf.image.resize(image, (224, 224))
    index, confidence, cam = predict(model, image)
    name = class_names[index]

    original = image.numpy() / 255.0
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    st.image(np.clip(0.6 * original + 0.4 * heat, 0, 1), width=400)

    if confidence < 0.7:
        st.warning("Not sure. Please upload a clearer leaf photo.")
    else:
        st.subheader(name.replace("_", " "))
        st.write(f"Confidence: {confidence:.1%}")
        st.info(next(text for key, text in ADVICE.items() if key in name))