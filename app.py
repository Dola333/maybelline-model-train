import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Maybelline Detection", layout="centered")
st.title("Maybelline Product Detection (YOLO11)")
st.write("Upload a photo and the model will find Maybelline products in it. "
         "This is a learning project trained on a small dataset, so expect some mistakes.")


@st.cache_resource
def load_model():
    return YOLO("best.pt")


model = load_model()
conf = st.slider("Confidence threshold", 0.1, 0.9, 0.3, 0.05)

file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    result = model.predict(image, conf=conf)[0]

    st.image(result.plot()[..., ::-1], caption="Detections", use_container_width=True)

    if len(result.boxes) == 0:
        st.info("Nothing detected. Try lowering the confidence threshold.")
    else:
        for box in result.boxes:
            st.write(f"{model.names[int(box.cls)]}: {float(box.conf):.2f}")