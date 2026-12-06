import tensorflow as tf
import numpy as np
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from PIL import Image
import matplotlib.pyplot as plt

def build_resnet50():
    inputs = layers.Input(shape=(96, 96, 3))

    x = layers.Rescaling(
        scale=1.0,
        offset=-127.5
    )(inputs)

    x = layers.Lambda(
        lambda t: tf.reverse(t, axis=[-1]),
        name="resnet_preprocessing"
    )(x)

    base = ResNet50(
        weights=None,
        include_top=False,
        input_shape=(96, 96, 3)
    )

    base.trainable = False

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return models.Model(
        inputs, outputs, name="ResNet50"
    )


import os
from pathlib import Path
root = Path(os.environ.get("PCAM_MODEL_DIR", Path(__file__).resolve().parent / "models"))
model = build_resnet50()
model.load_weights(root / "ResNet50.weights.h5")
assert model.count_params() == 23850113
base=next(l for l in model.layers if isinstance(l,tf.keras.Model))
pre=tf.keras.Model(model.input,model.get_layer('resnet_preprocessing').output)
head=model.layers[model.layers.index(base)+1:]
def predict(image):
    if image is None: raise ValueError('Upload an image first.')
    rgb=image.convert('RGB').resize((96,96))
    x=tf.convert_to_tensor(np.asarray(rgb)[None],dtype=tf.float32)
    with tf.GradientTape() as tape:
        features=base(pre(x),training=False)
        tape.watch(features)
        p=features
        for layer in head: p=layer(p,training=False)
        score=tf.where(p>=0.5,p,1-p)
    grads=tape.gradient(score,features)
    heat=tf.nn.relu(tf.reduce_sum(features[0]*tf.reduce_mean(grads,axis=(0,1,2)),axis=-1))
    heat=tf.math.divide_no_nan(heat,tf.reduce_max(heat)).numpy()
    heat=np.asarray(Image.fromarray(heat).resize((96,96),Image.Resampling.BILINEAR))
    colored=plt.get_cmap('jet')(heat)[...,:3]*255
    overlay=Image.fromarray(np.uint8(np.clip(.6*np.asarray(rgb)+.4*colored,0,255)))
    prob=float(p.numpy()[0,0])
    return {'Tumor-negative':1-prob,'Tumor-positive':prob},overlay

import gradio as gr
def run(image):
    try: return predict(image)
    except Exception as e: raise gr.Error(str(e))
demo=gr.Interface(fn=run,inputs=gr.Image(type='pil',label='Histopathology patch'),outputs=[gr.Label(label='Class probabilities'),gr.Image(label='Grad-CAM')],title='Breast Histopathology Classification — ResNet50',description='Research demonstration only. Not for clinical diagnosis.')
if __name__ == "__main__":
    demo.launch()