import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf

# LOAD MODEL
model = tf.keras.models.load_model('mobilenetv2_model.h5')

# CLASS NAMES
class_names = ['Cats', 'Dogs']

IMG_SIZE = 224

# CREATE WINDOW
root = tk.Tk()
root.title('MobileNetV2 Image Classifier')
root.geometry('500x600')

# LABELS
image_label = tk.Label(root)
image_label.pack(pady=20)

result_label = tk.Label(root, text='', font=('Arial', 18))
result_label.pack(pady=20)

# FUNCTION

def open_image():
    file_path = filedialog.askopenfilename()

    if file_path:
        img = Image.open(file_path).convert('RGB')

        display_img = img.resize((250, 250))
        photo = ImageTk.PhotoImage(display_img)

        image_label.config(image=photo)
        image_label.image = photo

        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)

        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        result = f'Prediction: {class_names[predicted_class]}\nConfidence: {confidence:.2f}%'

        result_label.config(text=result)

# BUTTON
btn = tk.Button(root, text='Upload Image', command=open_image, font=('Arial', 16))
btn.pack(pady=20)

root.mainloop()