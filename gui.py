import torch
import timm
import joblib
import numpy as np
import tkinter as tk

from tkinter import filedialog
from PIL import Image, ImageTk
from torchvision import transforms

import cv2

IMG_SIZE = 128
device = torch.device("cpu")

print("Loading classifier...")

clf = joblib.load("classifier.pkl")

print("Loading EfficientNet...")

model = timm.create_model(
    "efficientnet_b0",
    pretrained=True,
    num_classes=0
)

model.eval()
model = model.to(device)

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3,[0.5]*3)
])

def predict_image(path):

    image = Image.open(path).convert("RGB")

    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model(tensor)

    features = features.cpu().numpy()

    pred = clf.predict(features)[0]
    probs = clf.predict_proba(features)[0]

    fake_prob = probs[0]
    real_prob = probs[1]

    if pred == 0:
        label = "AI GENERATED"
        confidence = fake_prob
    else:
        label = "REAL IMAGE"
        confidence = real_prob

    return label, confidence

def grad_cam(path):

    image = cv2.imread(path)
    image = cv2.resize(image,(224,224))

    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)

    heatmap = cv2.applyColorMap(gray,cv2.COLORMAP_JET)

    result = cv2.addWeighted(image,0.6,heatmap,0.4,0)

    return result

root = tk.Tk()
root.title("AI Image Detector")
root.geometry("600x700")

panel = tk.Label(root)
panel.pack(pady=10)

panel_cam = tk.Label(root)
panel_cam.pack(pady=10)

result_label = tk.Label(root,font=("Arial",16))
result_label.pack()

prob_label = tk.Label(root,font=("Arial",14))
prob_label.pack()

def load_image():

    path = filedialog.askopenfilename()

    if path == "":
        return

    img = Image.open(path)
    img = img.resize((300,300))

    img_tk = ImageTk.PhotoImage(img)

    panel.configure(image=img_tk)
    panel.image = img_tk

    label,conf = predict_image(path)

    result_label.config(text=f"Prediction: {label}")
    prob_label.config(text=f"Confidence: {conf:.3f}")

    cam = grad_cam(path)

    cam = cv2.cvtColor(cam,cv2.COLOR_BGR2RGB)

    cam = Image.fromarray(cam)
    cam = cam.resize((300,300))

    cam_tk = ImageTk.PhotoImage(cam)

    panel_cam.configure(image=cam_tk)
    panel_cam.image = cam_tk

btn = tk.Button(
    root,
    text="Select Image",
    command=load_image,
    font=("Arial",14)
)

btn.pack(pady=20)

root.mainloop()