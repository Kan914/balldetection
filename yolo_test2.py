# predict_centers_to_images.py
import os
import cv2
import numpy as np
from ultralytics import YOLO
import CameraIO
import Intersection
import json

Enable_Draw = True
Enable_ShowImage = True
Enable_SaveData = True

# --- 設定 ---
OUT_DIR = r"output"
os.makedirs(OUT_DIR, exist_ok=True)

CONF = 0.25		   # 必要に応じて0.1～0.5調整

# --- 実行 ---
model = YOLO('v8n_ncnn_model', task='detect')  # load NCNN model

# https://stackoverflow.com/questions/28723670/intersection-over-union-between-two-detections
def calcIOU(boxA,boxB):
	# determine the (x, y)-coordinates of the intersection rectangle
	xA = max(boxA[0], boxB[0])
	yA = max(boxA[1], boxB[1])
	xB = min(boxA[2], boxB[2])
	yB = min(boxA[3], boxB[3])

	# compute the area of intersection rectangle
	interArea = (xB - xA) * (yB - yA)

	# compute the area of both the prediction and ground-truth
	# rectangles
	boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
	boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

	# compute the intersection over union by taking the intersection
	# area and dividing it by the sum of prediction + ground-truth
	# areas - the interesection area
	div = float(boxAArea + boxBArea - interArea)
	iou = 0
	if div != 0:
		iou = interArea / div

	# return the intersection over union value
	return iou

class BoxObject:
	def __init__(self,orig_shape,pos,size1,size2,index):
		w2 = orig_shape
		h2 = orig_shape

		x1 = pos[0] - (size1//2)
		y1 = pos[1] - (size1//2)
		x2 = x1 + size1
		y2 = y1 + size1
		self.roi = [ x1, y1, x2, y2 ]
		self.crop_size = size1

		self.roi2 = None
		if size2 is not None:
			x1 = pos[0] - (size2//2)
			y1 = pos[1] - (size2//2)
			x2 = x1 + size2
			y2 = y1 + size2
			self.roi2 = [ x1, y1, x2, y2 ]

		x1 = (index % 2) * w2
		y1 = (index // 2) * h2
		x1 += (w2 - size1) // 2
		y1 += (h2 - size1) // 2
		self.offset = [x1, y1]

	def crop(self,img1,img2):
		x1 = self.roi[0]
		y1 = self.roi[1]
		x2 = self.roi[2]
		y2 = self.roi[3]
		img1 = img1[y1:y2, x1:x2]

		x1 = self.offset[0]
		y1 = self.offset[1]
		x2 = x1 + self.crop_size
		y2 = y1 + self.crop_size
		img2[y1:y2, x1:x2] = img1

class DetectObject:
	def __init__(self,cls,roi,conf):
		self.cls = cls
		self.roi = roi
		self.conf = conf

	def __repr__(self):
		# ユーザーフレンドリーな表示
		return f"cls: {self.cls}, roi: {self.roi} conf: {self.conf}"

	#def __str__(self):
	#	return f"cls: {self.cls}, roi: {self.roi}"

	def draw(self,img,color):
		x1 = int(self.roi[0])
		y1 = int(self.roi[1])
		x2 = int(self.roi[2])
		y2 = int(self.roi[3])
		conf = self.conf

		if self.cls == 0:
			# 중심점만 표시 (박스 X)
			#cv2.circle(track_img, (cx, cy), 4, (0, 255, 0), -1)
			xc = (x1+x2)//2
			yc = (y1+y2)//2
			r = (x2-x1)//2
			cv2.circle(img, (xc, yc), r, color, 1)

		else:
			cv2.rectangle(img, (x1, y1), (x2, y2), color )

		label = f"{conf:.2f}"
		cv2.putText(
			img, label,
			(x1, y1 - 5),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.5, color, 1, cv2.LINE_AA
		)

CameraName = 'Camera#2'
camera_info = CameraIO.getInfo( CameraName )
cap = CameraIO.CameraIO( camera_info )
cap.start()

ball_crop_size = 100
club_crop_size = 160
club_center_size = 130

ball_box = None
club_boxes = None

line_threshold = 10

def point_line_distance(p, a, b):
	# p-a と p-b の距離ではなく、直線abへの垂線距離
	p = np.array(p, np.float32)
	a = np.array(a, np.float32)
	b = np.array(b, np.float32)
	ab = b - a
	denom = float(np.linalg.norm(ab) + 1e-9)
	num = abs(float(np.cross(ab, p - a)))
	return num / denom

def draw_box(img,roi,color):
	x1 = roi[0]
	y1 = roi[1]
	x2 = roi[2]
	y2 = roi[3]
	cv2.rectangle(img, (x1, y1), (x2, y2), color )

if Enable_SaveData:
	def print_label(img,obj,file):
		w = img.shape[1]
		h = img.shape[0]
		st = '{obj.cls} {obj.roi[0]/w} {obj.roi[1]/h} {obj.roi[2]/w} {obj.roi[3]/h}'
		print(st, file=file)

	prefix = 'ball260107'
	save_idx = 0
	while True:
		out_path = os.path.join(OUT_DIR, f"{prefix}_{save_idx:05d}.png")
		if not os.path.exists( out_path ):
			break
		save_idx += 1

def getTeeName(img_path):
	folder, basename = os.path.split( img_path )
	fname, ext = os.path.splitext( basename )
	sp = fname.split('_')
	return sp[0]

def loadTeeSetting(tee_name):
	print(f'{tee_name=}')
	#json_path = 'TeeSetting.json'
	json_path = tee_name + '.json'
	with open(json_path, 'r',encoding="utf-8") as file:
		info = json.load(file)
	return info

last_tee_name = None

while True:
	doSave = False
	if Enable_ShowImage:
		key = cv2.waitKey(1)
		if key == ord('q'):
			break
		elif key == ord('s'):
			doSave = True

	orig_img = cap.read()
	if orig_img is None:
		break

	tee_name = getTeeName( cap.ImageFiles[cap.MovieIndex] )
	#print(f'{tee_name=}')
	if tee_name != last_tee_name:
		last_tee_name = tee_name
		info = loadTeeSetting( tee_name )

		TeePos = info['TeePos']
		ClubPos = info['ClubPos']
		BallSize = info['BallSize']
		ball_box = None
		club_boxes = None

	if ball_box is None:
		box_center = [(TeePos[0]+TeePos[2]) // 2, (TeePos[1]+TeePos[3]) // 2]
		ball_box = BoxObject(club_crop_size, box_center, ball_crop_size, None, 0)

		club_boxes = [ BoxObject(club_crop_size, [ ClubPos[i*2], ClubPos[i*2+1] ], club_crop_size, club_center_size, i+1) for i in range(3) ]

	track_img = np.full((club_crop_size*2, club_crop_size*2, 3), 128, dtype=np.uint8)
	ball_box.crop( orig_img, track_img )
	for box in club_boxes:
		box.crop( orig_img, track_img )

	r = model(track_img, conf=CONF, verbose=False)[0]

	#検出結果を整理
	objects = []
	if r.boxes is not None and len(r.boxes) > 0:
		xyxy = r.boxes.xyxy.cpu().numpy()  # (N,4): x1,y1,w,h
		confs = r.boxes.conf.cpu().numpy()
		clses = r.boxes.cls.cpu().numpy().astype(int)
		for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, clses):
			#print(f"{cls=} {x1=:.1f} {y1=:.1f} {x2=:.1f} {y2=:.1f} {conf=:.3f}")
			if conf < 0.55:
				continue

			new_obj = DetectObject( cls, [x1, y1, x2, y2], conf )

			ignore = False
			for i in range( len(objects) ):
				obj = objects[i]
				ret = calcIOU(new_obj.roi, obj.roi)
				#print( f'{ret=}' )
				if ret > 0.7:
				#if ret > 0.95:
					if new_obj.conf > obj.conf:
						objects[i] = new_obj
					ignore = True
					break

			if not ignore:
				objects.append( new_obj )
				if Enable_Draw:
					new_obj.draw( track_img, (0, 255, 0) )

	#検出結果を4画面に割り振り
	clses = [ 0, 1, 1, 1 ]
	boxes = [ ball_box, club_boxes[0], club_boxes[1], club_boxes[2] ]
	box_objects = [ [] for i in range(4) ]
	for obj in objects:
		x1 = obj.roi[0]
		y1 = obj.roi[1]
		x2 = obj.roi[2]
		y2 = obj.roi[3]
		xc = (x1 + x2) / 2
		yc = (y1 + y2) / 2

		index = 0
		if xc >= club_crop_size:
			index += 1
		if yc >= club_crop_size:
			index += 2

		if obj.cls != clses[index]:
			continue

		#org座標系に変換
		box = boxes[ index ]
		x_offset = box.roi[0] - box.offset[0]
		y_offset = box.roi[1] - box.offset[1]
		x1 += x_offset
		y1 += y_offset
		x2 += x_offset
		y2 += y_offset
		xc += x_offset
		yc += y_offset
		obj.roi = [ x1, y1, x2, y2 ]

		if index == 0:
			ball_w = x2 - x1
			if ball_w < BallSize[0] or ball_w > BallSize[1]:
				continue

			dline = point_line_distance((xc, yc), (TeePos[0], TeePos[1]), (TeePos[2], TeePos[3]))
			if dline > line_threshold:
				continue

		else:
			roi3 = Intersection.calcBoxBoxIntersection(box.roi2, obj.roi)
			if roi3 is None:
				continue
			obj_size = (x2 - x1) * (y2 - y1)
			box_size = (roi3[2] - roi3[0]) * (roi3[3] - roi3[1])
			ratio = box_size / obj_size
			if ratio < 0.55:
				continue

		box_objects[ index ].append( obj )

	if Enable_SaveData:
		if doSave:
			out_path = os.path.join(OUT_DIR, f"{prefix}_{save_idx:05d}.png")
			cv2.imwrite(out_path, orig_img)

			txt_path = os.path.join(OUT_DIR, f"{prefix}_{save_idx:05d}.txt")
			file = open(txt_path, mode="w", encoding='utf8')

			for index in range(4):
				objs = box_objects[index]
				for obj in objs:
					print_label( orig_img, obj, file )

			file.close()

			save_idx += 1
			doSave = False

	if Enable_Draw:
		#元画像の上に描画
		for i in range(4):
			objs = box_objects[i]
			color = (0, 255, 0)

			if len(objs) > 0:
				obj = objs[0]

				color = (0, 255, 255)
				obj.draw( orig_img, color )

			box = boxes[i]
			if i == 0:
				box_roi = box.roi
			else:
				box_roi = box.roi2
			draw_box(orig_img, box_roi, color)

		cv2.line(orig_img, (TeePos[0], TeePos[1]), (TeePos[2], TeePos[3]), (0, 255, 0), 1)

	if Enable_ShowImage:
		scale = 2
		#scale = 3
		track_img = cv2.resize(track_img, (track_img.shape[1]*scale, track_img.shape[0]*scale))
		orig_img = cv2.resize(orig_img, (orig_img.shape[1]*scale, orig_img.shape[0]*scale))

		cv2.imshow('track_img', track_img)
		cv2.imshow('orig_img', orig_img)

cap.stop()
