import cv2
import numpy as np
import ncnn

# -----------------------------
# 1. NCNN ネットワークの読み込み
# -----------------------------
net = ncnn.Net()
net.load_param("v8n/golfball.ncnn.param")
net.load_model("v8n/golfball.ncnn.bin")

# -----------------------------
# 2. 入力画像の読み込みと前処理
# -----------------------------
img_path = "D:/temp/TeeupSensor/Images/test3/club_251226_4.png"

img = cv2.imread( img_path )

# YOLOv8 standard: 640x640 RGB
input_size = 640
h, w = img.shape[:2]

# Resize + letterbox
scale = input_size / max(h, w)
new_w, new_h = int(w * scale), int(h * scale)
resized = cv2.resize(img, (new_w, new_h))

# letterbox padding
pad_w, pad_h = input_size - new_w, input_size - new_h
top, bottom = pad_h // 2, pad_h - pad_h // 2
left, right = pad_w // 2, pad_w - pad_w // 2
padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
	cv2.BORDER_CONSTANT, value=(114,114,114))

# BGR -> RGB
padded = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

# CHW float32
blob = np.transpose(padded, (2,0,1)).astype(np.float32) / 255.0

# NCNN Mat に変換
#in_mat = ncnn.Mat(blob.shape, elemsize=4)  # shape=(c,h,w)
#in_mat[:] = blob.flatten()

in_mat = ncnn.Mat(array=blob)

## HWC -> CHW, float32 normalization [0,1]
#blob = np.array(padded, dtype=np.float32) / 255.0
#blob = np.transpose(blob, (2,0,1))  # CHW

## -----------------------------
## 3. NCNN 入力用 Mat に変換
## -----------------------------
#in_mat = ncnn.Mat(blob.shape[2], blob.shape[1], blob.shape[0], blob.tobytes(), copy=True)

# -----------------------------
# 4. 推論
# -----------------------------
ex = net.create_extractor()

ex.input("in0", in_mat)  # YOLOv8 NCNN input layer名を確認

ret, out_mat = ex.extract("output")  # 出力 layer 名を確認

if ret != 0:
	print("NCNN inference failed")
else:
	# out_mat は float32 の 2D 配列 (num_boxes x (5+num_classes))
	output = np.frombuffer(out_mat.data, dtype=np.float32)

	output = output.reshape((out_mat.h, out_mat.w))  # 適切に reshape

	print("NCNN output shape:", output.shape)
	print(output[:5])  # 上位5件を確認

# -----------------------------
# 5. 後処理（YOLOv8 NMS 等）
# -----------------------------
# 必要に応じて NMS + スケーリングを追加

