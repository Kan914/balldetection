from ultralytics import YOLO

model = YOLO("./v8n/golfball.pt")
model.export(
	format="onnx",
	imgsz=320,
	opset=13,
	simplify=True,
	dynamic=False,
	device='cpu'
	)

