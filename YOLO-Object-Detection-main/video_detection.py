import cv2
import imageio
from ultralytics import YOLO
import tempfile
import os

def detect_video(video_path):
    model = YOLO("yolov8n.pt")
    reader = imageio.get_reader(video_path)
    fps = reader.get_meta_data().get("fps", 20)
    temp_dir = tempfile.mkdtemp()
    output_path = os.path.join(temp_dir, "output.mp4")
    writer = imageio.get_writer(output_path, fps=fps)

    for frame in reader:
        result = model.predict(frame)[0]
        annotated = result.plot()
        writer.append_data(annotated)

    writer.close()
    return output_path
if __name__ == "__main__":
    output = detect_video("input.mp4")
    print("Output saved at:", output)