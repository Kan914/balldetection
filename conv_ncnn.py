
# Export a YOLO PyTorch model to NCNN format
from ultralytics import YOLO

# Load a YOLO11n PyTorch model
#model = YOLO("./v5n/golfball.pt")
#model = YOLO("./v5s/golfball.pt")

model = YOLO("./v8n/golfball.pt")
#model = YOLO("./v8s/golfball.pt")

# Export the model to NCNN format
model.export(format="ncnn")

