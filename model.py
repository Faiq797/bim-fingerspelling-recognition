"""
Model definition.

Architecture (exactly as specified in the proposal):

    Input 224 x 224 x 3
        -> MobileNetV2 backbone (ImageNet pretrained, no top)
        -> GlobalAveragePooling2D
        -> Dropout
        -> Dense(num_classes, softmax)
"""
import tensorflow as tf
from tensorflow.keras import layers, models

from config import IMG_SIZE, CHANNELS, DROPOUT


def build_model(num_classes: int, dropout: float = DROPOUT):
    """Return (model, base_model).

    base_model is returned separately so the training script can freeze it for
    stage 1 and selectively unfreeze it for fine-tuning in stage 2.
    """
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, CHANNELS),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False  # stage 1: backbone frozen

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, CHANNELS))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="bim_mobilenetv2")
    return model, base
