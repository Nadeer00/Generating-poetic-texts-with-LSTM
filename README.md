# Generating Poetic Texts with RNNs

A small experiment in training a character-level Recurrent Neural Network (RNN) to generate Shakespeare-style text.

This project downloads a subset of Shakespeare's complete works and trains a Keras `Sequential` model with an `LSTM` layer to predict the next character in a sequence.

---

## ✅ What this project does

- Downloads the Shakespeare dataset from TensorFlow's hosted dataset.
- Prepares character-level training data (40-char sequences, sliding window).
- Trains an LSTM-based character model to predict the next character.
- Saves the trained Keras model to `textgenerator.keras`.

---

## 🧰 Tech Stack

- **Python** (3.8+ recommended)
- **TensorFlow** (tested with TensorFlow 2.x)
- **NumPy**

---

## 🚀 Getting Started (Setup)

### 1) Create and activate the virtual environment (Windows PowerShell)

```powershell
python -m venv env
.\env\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

> If you don’t have a `requirements.txt`, the key packages are:
>
> ```text
> tensorflow
> numpy
> ```

---

## ▶️ Run the training script

```powershell
& ".\env\Scripts\python.exe" main.py
```

This will:
- Download `shakespeare.txt` (if not already present)
- Train the model for a few epochs
- Save the trained model to `textgenerator.keras`

---

## 📦 Output

After training completes, the model file will be saved as:

- `textgenerator.keras`

You can later load this model with `tf.keras.models.load_model("textgenerator.keras")`.

---

## 📝 Example output (generated text)

Below is an example of what a trained model can generate. The exact output will vary each run, but it should resemble Shakespearean phrasing.

```
to be, or not to be: that is the question:
whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
```

### Generate your own sample

After training, you can generate new text by loading the model and running a simple ``predict`` loop. For example:

```python
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("textgenerator.keras")

# (re-use the same `char_to_index`/`index_to_char` mapping used during training)
# seed_text should be 40 characters long
seed_text = "to be, or not to be: that is the quest"

def sample(preds, temperature=1.0):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)

generated = seed_text
for _ in range(200):
    x_pred = np.zeros((1, len(seed_text), len(char_to_index)))
    for t, char in enumerate(seed_text):
        x_pred[0, t, char_to_index[char]] = 1

    preds = model.predict(x_pred, verbose=0)[0]
    next_index = sample(preds, temperature=0.8)
    next_char = index_to_char[next_index]

    generated += next_char
    seed_text = seed_text[1:] + next_char

print(generated)
```

---

## 📌 Notes / Improvements

- The training currently uses one LSTM layer with 128 units and trains for 4 epochs.
- You can experiment with different sequence lengths, model depth, or learning rates.
- For faster training, consider using GPUs via WSL2 + TensorFlow-DirectML (Windows native GPU support is limited).

---

## 📄 License

This project is provided as-is for educational purposes. No license is specified.
