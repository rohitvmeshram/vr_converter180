import os
os.environ["STREAMLIT_HOME"] = "/tmp"
os.environ["STREAMLIT_CONFIG_DIR"] = "/tmp"
os.environ["XDG_CONFIG_HOME"] = "/tmp"
import streamlit as st
import cv2
import numpy as np
from transformers import pipeline
from PIL import Image
import os
import tempfile
import subprocess

# Load depth estimation model
@st.cache_resource
def load_depth_model():
    return pipeline("depth-estimation", model="LiheYoung/depth-anything-small-hf", use_fast=True)

# Simple DIBR for left/right views
def dibr_stereo(image, depth):
    height, width, _ = image.shape
    depth = cv2.resize(depth, (width, height)) / 255.0  # Normalize depth

    # Shift pixels for left/right views
    shift = 0.05 / (depth + 1e-6)  # Basic disparity
    left = np.zeros_like(image)
    right = np.zeros_like(image)
    for y in range(height):
        for x in range(width):
            shift_x = int(shift[y, x] * width / 2)
            if 0 <= x + shift_x < width:
                left[y, x + shift_x] = image[y, x]
            if 0 <= x - shift_x < width:
                right[y, x - shift_x] = image[y, x]

    # Fill holes with simple inpainting
    mask_left = np.all(left == 0, axis=2).astype(np.uint8)
    mask_right = np.all(right == 0, axis=2).astype(np.uint8)
    left = cv2.inpaint(left, mask_left, 3, cv2.INPAINT_TELEA)
    right = cv2.inpaint(right, mask_right, 3, cv2.INPAINT_TELEA)
    return left, right

# Combine into side-by-side
def combine_sbs(left, right):
    return np.hstack((left, right))

# Add VR 180 metadata
def add_vr180_metadata(input_path, output_path, spatial_media_path):
    cmd = [
        'python', os.path.join(spatial_media_path, 'spatialmedia', '__main__.py'),
        '-i',
        '--stereo=left-right',
        input_path,
        output_path
    ]
    subprocess.run(cmd, check=True)

# Streamlit app
st.title("2D to VR 180 Converter")
st.markdown("Upload a short 2D video to create a 3D VR 180 experience.")

uploaded_file = st.file_uploader("Choose a video (MP4, AVI, MOV)", type=["mp4", "avi", "mov"])
spatial_media_path = st.text_input("Path to spatial-media folder", value=r"C:\Users\Administrator\Downloads\vr_converter\spatial-media")

if uploaded_file and spatial_media_path:
    if st.button("Convert"):
        with st.spinner("Processing..."):
            with tempfile.TemporaryDirectory() as tmpdir:
                # Save uploaded video
                input_path = os.path.join(tmpdir, "input.mp4")
                with open(input_path, "wb") as f:
                    f.write(uploaded_file.read())

                # Get video info
                cap = cv2.VideoCapture(input_path)
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()

                # Progress bar
                progress = st.progress(0)
                status = st.empty()

                # Process video
                depth_model = load_depth_model()
                sbs_path = os.path.join(tmpdir, "sbs.mp4")
                writer = cv2.VideoWriter(sbs_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width * 2, height)) # type: ignore

                cap = cv2.VideoCapture(input_path)
                for i in range(frame_count):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    depth_result = depth_model(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    depth = np.array(depth_result["depth"]).astype(np.uint8) # type: ignore
                    left, right = dibr_stereo(frame, depth)
                    sbs_frame = combine_sbs(left, right)
                    writer.write(sbs_frame)
                    progress.progress((i + 1) / frame_count)
                    status.text(f"Frame {i+1}/{frame_count}")

                writer.release()
                cap.release()

                # Add VR metadata
                vr_path = os.path.join(tmpdir, "vr180.mp4")
                try:
                    add_vr180_metadata(sbs_path, vr_path, spatial_media_path)
                except:
                    st.error("Invalid spatial-media path. Please check and try again.")
                    st.stop()

                # Preview
                st.markdown("### Preview (Side-by-Side)")
                st.video(vr_path)

                # Download
                with open(vr_path, "rb") as f:
                    st.download_button("Download VR 180 Video", f, file_name="vr180.mp4")

st.markdown("**Note**: Use a short clip (10-30s). View output in a VR headset.")