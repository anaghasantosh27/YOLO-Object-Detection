import streamlit as st
from PIL import Image
import numpy as np
import cv2
import tempfile
import imageio

# Image Detection Function
def run_image_detection(model):
    uploaded_file = st.file_uploader("Upload image", type=["png", "jpg", "jpeg"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded image", use_column_width=True)

        if st.button("Run Image Parsing"):
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            result = model.predict(frame, verbose=False)
            annotated_image = result[0].plot()
            annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
            st.image(annotated_image, caption="Detected", use_column_width=True)

# Video Detection Function
def run_video_detection(model):
    uploaded_file = st.file_uploader("Upload video", type=["mp4", "avi", "mov"])
    if uploaded_file:
        # Save uploaded video to a temporary file
        temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp_video.write(uploaded_file.read())
        temp_video.close()
        video_path = temp_video.name

        if st.button("Run Video Parsing"):
            reader = imageio.get_reader(video_path)
            fps = reader.get_meta_data()['fps']

            out_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            writer = imageio.get_writer(out_file.name, fps=fps, codec='libx264')

            progress_bar = st.progress(0)
            total_frames = reader.count_frames()

            for i, frame in enumerate(reader):
                frame_resized = cv2.resize(frame, (640, 640))
                results = model.predict(frame_resized, verbose=False)
                annotated_frame = results[0].plot()
                annotated_frame = cv2.resize(annotated_frame, (frame.shape[1], frame.shape[0]))
                writer.append_data(annotated_frame.astype(np.uint8))
                progress_bar.progress((i + 1) / total_frames)

            reader.close()
            writer.close()
            st.success("Video processed successfully!")
            st.video(out_file.name, start_time=0)

# Streamlit App Layout
def main(model):
    st.title("Object Detection App")
    mode = st.radio("Choose mode", ["Image Detection", "Video Detection"])

    if mode == "Image Detection":
        run_image_detection(model)
    else:
        run_video_detection(model)