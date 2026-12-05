import os

import streamlit as st
import torch
import torchvision.transforms.functional as F
from PIL import Image, ImageDraw

from config import CONFIG
from scripts.dataset import KITTI_CLASSES
from scripts.model import KittiGridDetector
from scripts.utils import decode_predictions

st.set_page_config(page_title="KITTI Object Detection Demo", layout="wide")
st.title("KITTI Grid Detector — Demo")

@st.cache_resource
def load_model(ckpt_path):
    device = torch.device("cpu")
    model = KittiGridDetector(num_classes=8, freeze_backbone=False).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model

ckpt_path = os.path.join(CONFIG["checkpoint_dir"], "sanity_model.pt")
if not os.path.exists(ckpt_path):
    st.error(f"No checkpoint file: {ckpt_path}. First run train.py.")
    st.stop()

model = load_model(ckpt_path)

# settings and an image selection
st.sidebar.header("Detection settings")
conf_thresh = st.sidebar.slider("Confidence", 0.1, 0.95, 0.5, 0.05)

source_mode = st.sidebar.radio("Image source:", ["Test dataset", "Upload"])
selected_img = None

if source_mode == "Test dataset":
    img_dir = os.path.join(CONFIG["data_dir"], "images")
    files = sorted([f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))])
    chosen_file = st.sidebar.selectbox("Choose:", files)
    if chosen_file:
        selected_img = Image.open(os.path.join(img_dir, chosen_file)).convert("RGB")
else:
    uploaded = st.sidebar.file_uploader("Upload (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded:
        selected_img = Image.open(uploaded).convert("RGB")

# prediction and annotations
if selected_img is not None:
    resized_img = selected_img.resize((512, 256))
    img_tensor = F.to_tensor(resized_img).unsqueeze(0)

    with torch.no_grad():
        preds = model(img_tensor)
        decoded = decode_predictions(preds, conf_threshold=conf_thresh, img_size=(256, 512))[0]

    draw_img = resized_img.copy()
    draw = ImageDraw.Draw(draw_img)

    for box, score, label_id in zip(decoded["boxes"], decoded["scores"], decoded["labels"]):
        x_min, y_min, x_max, y_max = box.tolist()
        cls_name = KITTI_CLASSES.get(label_id.item(), str(label_id.item()))
        caption = f"{cls_name} ({score.item():.2f})"

        draw.rectangle([x_min, y_min, x_max, y_max], outline="#00FF00", width=2)
        draw.text((x_min + 3, max(0, y_min - 12)), caption, fill="#FFFF00")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input image (256x512)")
        st.image(resized_img, use_container_width=True)
    with col2:
        st.subheader(f"Result (found: {len(decoded['boxes'])})")
        st.image(draw_img, use_container_width=True)