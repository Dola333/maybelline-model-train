# Maybelline Product Detection (YOLO11)

Object detection model that finds Maybelline products in photos.

**Live demo:** [Try it on Hugging Face](https://maybelline-model-train-rebsxslccgervw6mbct9il.streamlit.app/)

## About
- Model: YOLO11n (Ultralytics), trained on a small self-collected dataset labeled in Roboflow
- App: Streamlit, hosted on Hugging Face Spaces

## Limitations
Small dataset and uneven classes, so the model makes mistakes, especially on product photos unlike the training images. Next step: add more photos per class and retrain.


