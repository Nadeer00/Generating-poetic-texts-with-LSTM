"""Generate Shakespeare-style text using a trained character-level RNN.

This script loads a pre-trained Keras model saved as `textgenerator.keras` and
uses it to generate new text samples at different temperature settings.

The model is trained (in a separate script or run mode) on a subset of
Shakespeare's works, encoding characters as one-hot vectors.

To retrain the model, un-comment the preprocessing + training block below and
run the file with a valid TensorFlow installation.
"""

import random

import numpy as np
import tensorflow as tf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Sequence length used during training; must match the model input shape.
SEQ_LENGTH = 40

# Subset of the Shakespeare text to speed up training / generation.
TEXT_SLICE_START = 300_000
TEXT_SLICE_END = 800_000

# Trained model artifact (saved in Keras format).
MODEL_PATH = "textgenerator.keras"

# ---------------------------------------------------------------------------
# Dataset loading / character mapping
# ---------------------------------------------------------------------------

# Download Shakespeare dataset if needed.
filepath = tf.keras.utils.get_file(
    "shakespeare.txt",
    "https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt",
)

# Load and normalize text.
text = open(filepath, "rb").read().decode("utf-8").lower()
text = text[TEXT_SLICE_START:TEXT_SLICE_END]

# Build lookup tables for one-hot encoding.
characters = sorted(set(text))
char_to_index = {c: i for i, c in enumerate(characters)}
index_to_char = {i: c for i, c in enumerate(characters)}

# ---------------------------------------------------------------------------
# Optional training flow (disabled by default)
# ---------------------------------------------------------------------------

"""
STEP_SIZE = 3
sentences = []
next_characters = []

for i in range(0, len(text) - SEQ_LENGTH, STEP_SIZE):
    sentences.append(text[i : i + SEQ_LENGTH])
    next_characters.append(text[i + SEQ_LENGTH])

# One-hot encode inputs and targets.
X = np.zeros((len(sentences), SEQ_LENGTH, len(characters)), dtype=bool)
y = np.zeros((len(sentences), len(characters)), dtype=bool)

for i, sentence in enumerate(sentences):
    for t, char in enumerate(sentence):
        X[i, t, char_to_index[char]] = 1
    y[i, char_to_index[next_characters[i]]] = 1

# Build the model.
model = tf.keras.Sequential(
    [
        tf.keras.layers.LSTM(128, input_shape=(SEQ_LENGTH, len(characters))),
        tf.keras.layers.Dense(len(characters)),
        tf.keras.layers.Activation("softmax"),
    ]
)

model.compile(
    loss="categorical_crossentropy",
    optimizer=tf.keras.optimizers.RMSprop(learning_rate=0.01),
)

# Train the model.
model.fit(X, y, batch_size=256, epochs=4)

# Save the trained model.
model.save(MODEL_PATH)
"""


# ---------------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------------

# Load the trained model for text generation.
model = tf.keras.models.load_model(MODEL_PATH)

def sample(preds: np.ndarray, temperature: float = 1.0) -> int:
    """Sample an index from a probability distribution with temperature scaling."""

    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(preds)
    probas = np.random.multinomial(1, preds, 1)

    return int(np.argmax(probas))

def generate_text(length: int, temperature: float) -> str:
    """Generate `length` characters of text using the loaded model."""

    start_index = random.randint(0, len(text) - SEQ_LENGTH - 1)
    sentence = text[start_index : start_index + SEQ_LENGTH]
    generated = sentence

    for _ in range(length):
        # One-hot encode the current seed sentence.
        sampled = np.zeros((1, SEQ_LENGTH, len(characters)))
        for t, char in enumerate(sentence):
            sampled[0, t, char_to_index[char]] = 1

        preds = model.predict(sampled, verbose=0)[0]
        next_index = sample(preds, temperature)
        next_char = index_to_char[next_index]

        generated += next_char
        sentence = sentence[1:] + next_char

    return generated
temperatures = [0.2, 0.4, 0.6, 0.8, 1.0]
for temp in temperatures:
    print(f"--------------- temperature={temp} ---------------")
    print(generate_text(300, temp))
    print()
