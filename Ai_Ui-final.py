import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np
import tensorflow as tf
import os
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox

# Interactive MNIST 

# Config

RETRAIN_AFTER = 20
DATA_FILE = "user_data.npz"
canvas_size = 280


# Load trained models (only Adam)
mlp_models = {
    'Sigmoid': tf.keras.models.load_model("mnist_mlp_sigmoid_adam.h5"),
    'Tanh': tf.keras.models.load_model("mnist_mlp_tanh_adam.h5"),
    'ReLU': tf.keras.models.load_model("mnist_mlp_relu_adam.h5")
}

cnn_models = {
    'Sigmoid': tf.keras.models.load_model("mnist_cnn_sigmoid_adam.h5"),
    'Tanh': tf.keras.models.load_model("mnist_cnn_tanh_adam.h5"),
    'ReLU': tf.keras.models.load_model("mnist_cnn_relu_adam.h5")
}


# Canvas setup
image = Image.new("L", (canvas_size, canvas_size), 255)
draw = ImageDraw.Draw(image)

fig, ax = plt.subplots(figsize=(5,5))
plt.subplots_adjust(bottom=0.35)
ax.set_title("Draw a digit (0-9) with mouse")
ax.axis('off')
canvas_img = ax.imshow(np.array(image), cmap='gray', vmin=0, vmax=255)

drawing = False
radius = 8


# Mouse drawing
def on_press(event):
    global drawing
    drawing = True
    draw_circle(event)

def on_release(event):
    global drawing
    drawing = False

def on_motion(event):
    if drawing and event.xdata is not None and event.ydata is not None:
        draw_circle(event)

def draw_circle(event):
    x, y = int(event.xdata), int(event.ydata)
    draw.ellipse([x-radius, y-radius, x+radius, y+radius], fill=0)
    canvas_img.set_data(np.array(image))
    fig.canvas.draw_idle()

fig.canvas.mpl_connect('button_press_event', on_press)
fig.canvas.mpl_connect('button_release_event', on_release)
fig.canvas.mpl_connect('motion_notify_event', on_motion)


# Image preprocessing

def get_image_mlp():
    arr = np.array(image.resize((28,28)))
    arr = 255 - arr
    arr = arr / 255.0
    return arr.reshape(1,784)

def get_image_cnn():
    arr = np.array(image.resize((28,28)))
    arr = 255 - arr
    arr = arr / 255.0
    return arr.reshape(1,28,28,1)


# Predict function

def predict(event=None):
    img_mlp = get_image_mlp()
    img_cnn = get_image_cnn()
    results = []

    for name, model in mlp_models.items():
        pred = model.predict(img_mlp, verbose=0)[0]
        digit = np.argmax(pred)
        conf = pred[digit]*100
        results.append(f"MLP ({name}) {conf:.2f}% --> {digit}")

    for name, model in cnn_models.items():
        pred = model.predict(img_cnn, verbose=0)[0]
        digit = np.argmax(pred)
        conf = pred[digit]*100
        results.append(f"CNN ({name}) {conf:.2f}% --> {digit}")

    output_box.set_val("\n".join(results))


# Clear canvas

def clear(event=None):
    global image, draw
    image = Image.new("L", (canvas_size, canvas_size), 255)
    draw = ImageDraw.Draw(image)
    canvas_img.set_data(np.array(image))
    fig.canvas.draw_idle()
    output_box.set_val("")
    label_box.set_val("")


# Save user sample

def save_sample(img_array, label):
    if os.path.exists(DATA_FILE):
        data = np.load(DATA_FILE)
        images = data["images"]
        labels = data["labels"]
    else:
        images = np.empty((0,784))
        labels = np.empty((0,))

    images = np.vstack([images, img_array])
    labels = np.append(labels, label)
    np.savez(DATA_FILE, images=images, labels=labels)
    return len(labels)


# Teach function

def teach(event=None):
    try:
        true_label = int(label_box.text)
        if true_label < 0 or true_label > 9:
            raise ValueError
    except:
        output_box.set_val("Enter a valid digit (0-9)")
        return

    img_mlp = get_image_mlp()
    img_cnn = get_image_cnn()

    sample_count = save_sample(img_mlp, true_label)
    output_box.set_val(f"Sample saved successfully (Total: {sample_count})")

    if sample_count % RETRAIN_AFTER == 0:
        retrain_models()


# Retrain models 

def retrain_models():
    data = np.load(DATA_FILE)
    images = data["images"]
    labels = data["labels"]

    output_box.set_val("Retraining models... Please wait")
    fig.canvas.draw_idle()

    for name, model in mlp_models.items():
        model.fit(images, labels, epochs=3, verbose=0)
        model.save(f"mnist_mlp_{name.lower()}_adam.h5")

    for name, model in cnn_models.items():
        model.fit(images, labels, epochs=3, verbose=0)
        model.save(f"mnist_cnn_{name.lower()}_adam.h5")

    output_box.set_val("Models retrained successfully!")


# UI Buttons

ax_predict = plt.axes([0.05, 0.25, 0.2, 0.05])
ax_clear   = plt.axes([0.3, 0.25, 0.2, 0.05])
ax_teach   = plt.axes([0.55,0.25,0.2,0.05])
output_ax  = plt.axes([0.05,0.05,0.9,0.15])
label_ax   = plt.axes([0.55,0.20,0.2,0.04])

btn_predict = Button(ax_predict, 'Predict')
btn_predict.on_clicked(predict)

btn_clear = Button(ax_clear, 'Clear')
btn_clear.on_clicked(clear)

btn_teach = Button(ax_teach, 'Teach')
btn_teach.on_clicked(teach)

output_box = TextBox(output_ax, 'Output', initial="")
label_box = TextBox(label_ax, 'True Label', initial="")

plt.show()

# Load trained models

model_sigmoid = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "mnist_sigmoid.h5")
)

model_tanh = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "mnist_tanh.h5")
)



# Main application window

root = tk.Tk()
root.title("Interactive MNIST Trainer")
root.geometry("540x720")


# Drawing canvas setup

canvas_size = 280
canvas = tk.Canvas(root, width=canvas_size, height=canvas_size, bg="white")
canvas.pack(pady=10)

# Hidden image used for processing (same content as canvas)
image = Image.new("L", (canvas_size, canvas_size), 255)
draw = ImageDraw.Draw(image)

def paint(event):
    """
    Draw on the canvas using the mouse.
    The same drawing is mirrored into the PIL image.
    """
    x, y = event.x, event.y
    radius = 8
    canvas.create_oval(x-radius, y-radius, x+radius, y+radius,
                       fill="black", outline="black")
    draw.ellipse([x-radius, y-radius, x+radius, y+radius], fill=0)

canvas.bind("<B1-Motion>", paint)


# Image preprocessing (MNIST compatible)

def get_processed_image():
    """
    Convert the drawn image to MNIST format:
    - Resize to 28x28
    - Invert colors
    - Normalize to [0, 1]
    - Flatten to (1, 784)
    """
    img = image.resize((28, 28))
    arr = np.array(img)
    arr = 255 - arr
    arr = arr / 255.0
    return arr.reshape(1, 784)


# Prediction using both models

def predict():
    """
    Predict the drawn digit using both Sigmoid and Tanh models.
    Displays predicted class and confidence for each model.
    """
    img_array = get_processed_image()

    pred_sigmoid = model_sigmoid.predict(img_array, verbose=0)[0]
    pred_tanh = model_tanh.predict(img_array, verbose=0)[0]

    digit_sigmoid = np.argmax(pred_sigmoid)
    digit_tanh = np.argmax(pred_tanh)

    conf_sigmoid = pred_sigmoid[digit_sigmoid] * 100
    conf_tanh = pred_tanh[digit_tanh] * 100

    result_label.config(
        text=(
            f"Sigmoid Predict: {digit_sigmoid} ({conf_sigmoid:.2f}%)\n"
            f"Tanh Predict: {digit_tanh} ({conf_tanh:.2f}%)"
        )
    )


# Save a user-labeled training sample

def save_sample(img_array, label):
    """
    Save the processed image and its true label.
    Samples are accumulated in a .npz file.
    """
    if os.path.exists(DATA_FILE):
        data = np.load(DATA_FILE)
        images = data["images"]
        labels = data["labels"]
    else:
        images = np.empty((0, 784))
        labels = np.empty((0,))

    images = np.vstack([images, img_array])
    labels = np.append(labels, label)

    np.savez(DATA_FILE, images=images, labels=labels)
    return len(labels)


# Teach function (user provides true label)

def teach():
    """
    Store the drawn image with the correct label provided by the user.
    Automatically retrains models after enough samples are collected.
    """
    try:
        true_label = int(entry_label.get())
        if true_label < 0 or true_label > 9:
            raise ValueError
    except ValueError:
        status_label.config(text="Please enter a valid digit (0–9)", fg="red")
        return

    img_array = get_processed_image()
    sample_count = save_sample(img_array, true_label)

    status_label.config(
        text=f"Sample saved successfully (Total samples: {sample_count})",
        fg="green"
    )

    if sample_count % RETRAIN_AFTER == 0:
        retrain_models()


# Retrain both models using collected user data

def retrain_models():
    """
    Fine-tune both models using user-provided samples
    and save updated models to disk.
    """
    data = np.load(DATA_FILE)
    images = data["images"]
    labels = data["labels"]

    status_label.config(text="Retraining models... Please wait", fg="blue")
    root.update()

    model_sigmoid.fit(images, labels, epochs=3, verbose=0)
    model_tanh.fit(images, labels, epochs=3, verbose=0)

    model_sigmoid.save("mnist_sigmoid.h5")
    model_tanh.save("mnist_tanh.h5")

    status_label.config(text="Models retrained successfully", fg="green")

-
# Clear canvas and reset UI

def clear():
    """
    Clear the drawing canvas and reset labels.
    """
    canvas.delete("all")
    draw.rectangle([0, 0, canvas_size, canvas_size], fill=255)
    result_label.config(text="Sigmoid Predict: ?\nTanh Predict: ?")
    entry_label.delete(0, tk.END)
    status_label.config(text="")


# UI controls

btn_predict = tk.Button(root, text="Predict", command=predict, font=("Arial", 14))
btn_predict.pack(pady=5)

tk.Label(root, text="Enter the true digit (0–9):", font=("Arial", 12)).pack(pady=5)

entry_label = tk.Entry(root, font=("Arial", 14), justify="center")
entry_label.pack()

btn_teach = tk.Button(root, text="Teach Model", command=teach, font=("Arial", 14))
btn_teach.pack(pady=5)

btn_clear = tk.Button(root, text="Clear", command=clear, font=("Arial", 12))
btn_clear.pack(pady=5)


# Output labels

result_label = tk.Label(
    root,
    text="Sigmoid Predict: ?\nTanh Predict: ?",
    font=("Arial", 18)
)
result_label.pack(pady=15)

status_label = tk.Label(root, text="", font=("Arial", 12))
status_label.pack(pady=10)

root.mainloop()
