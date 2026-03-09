import streamlit as st
from PIL import Image
import imageio
import numpy as np
from image_detection import detect_image
from video_detection import detect_video

st.set_page_config(page_title="YOLO Detection App", layout="wide")
st.markdown(
    """
    <h1 style='text-align: center; color: #4CAF50;'>YOLO Detection App</h1>
    <p style='text-align: center; font-size: 18px;'>Upload an image or video to see object detection in action</p>
    <hr style='border: 1px solid #ddd;'>
    """,
    unsafe_allow_html=True
)

mode = st.selectbox("Select Detection Mode", ["Image Detection", "Video Detection"])

if mode == "Image Detection":
    uploaded_image = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
    if uploaded_image:
        image = Image.open(uploaded_image).convert("RGB")
        annotated = detect_image(np.array(image))

        st.markdown("### Image Detection Result")
        col1, col2 = st.columns(2)
        col1.image(image, caption="Original", use_column_width=True)
        col2.image(annotated, caption="Detected", use_column_width=True)

elif mode == "Video Detection":
    uploaded_video = st.file_uploader("Upload a Video", type=["mp4"])
    if uploaded_video:
        st.markdown("### Video Detection Result")
        with st.spinner("Processing video..."):
            temp_path = f"temp_{uploaded_video.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_video.read())
            output_path = detect_video(temp_path)

        col1, col2 = st.columns(2)
        col1.video(temp_path)
        with open(output_path, "rb") as f:
            video_bytes = f.read()
        col2.video(video_bytes)
        st.download_button("Download Annotated Video", data=video_bytes, file_name="detected.mp4", mime="video/mp4")