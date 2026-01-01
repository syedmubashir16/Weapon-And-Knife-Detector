---
title: Weapon & Knife Detection
emoji: 🔪
colorFrom: red
colorTo: gray
sdk: streamlit
sdk_version: "1.28.0"
app_file: app.py
pinned: false
---

# 🔪 Weapon & Knife Detection App

This Streamlit app uses a YOLOv8 model to detect weapons (such as knives) in uploaded images. It is deployed on Hugging Face Spaces and runs entirely in the browser.

⚠️ **Disclaimer:** This project is intended for educational and research purposes only. It should not be used as a substitute for professional security systems. Always follow local laws and regulations when applying computer vision models in real‑world scenarios.

## 🔍 Features
- Upload an image (JPG/PNG)
- Detect knives and other weapon classes using YOLOv8
- Display bounding boxes and labels
- Show detection summary with class counts

## 🧠 Model
- Trained on a custom dataset of weapon images
- YOLOv8 architecture (Ultralytics)
- Inference powered by `ultralytics` and `Pillow`

## 🛠️ Tech Stack
- Streamlit
- Ultralytics YOLO
- Pillow
- Python 3.11

## 📦 Installation (for local use)
```bash
pip install -r requirements.txt
streamlit run app.py