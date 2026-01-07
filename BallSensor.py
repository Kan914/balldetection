# predict_centers_to_images.py
import os
import numpy as np
from ultralytics import YOLO
import PaMsg
import CameraIO
import Intersection
import threading
import queue
import time
import json

Enable_RecVid = False
Enable_SaveImage = False

if Enable_SaveImage:
	# --- 設定 ---
	OUT_DIR = r"centers_out"
	os.makedirs(OUT_DIR, exist_ok=True)

if Enable_RecVid:
	import cv2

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

def point_line_distance(p, a, b):
	# p-a と p-b の距離ではなく、直線abへの垂線距離
	p = np.array(p, np.float32)
	a = np.array(a, np.float32)
	b = np.array(b, np.float32)
	ab = b - a
	denom = float(np.linalg.norm(ab) + 1e-9)
	num = abs(float(np.cross(ab, p - a)))
	return num / denom

if Enable_SaveImage:
	def draw_box(img,roi,color):
		x1 = roi[0]
		y1 = roi[1]
		x2 = roi[2]
		y2 = roi[3]
		cv2.rectangle(img, (x1, y1), (x2, y2), color )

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

class BallSensor:
	def __init__(self):
		self.req = queue.Queue()
		self.res = queue.Queue()
		self.run = False

		self.soBallSensor = PaMsg.PaMsg('BallSensor', True)
		self.soTeeMain = PaMsg.PaMsg('TeeMain', False)

		self.ball_box = None
		self.club_boxes = None

	def start(self):
		self.run = True
		t = threading.Thread(target=self.BallDetectThread)
		t.start()

	def stop(self):
		self.run = False
		self.req.put( ('quit') )

	def idle(self):
		cmd, param, addr = self.soBallSensor.recvCmd()
		if cmd != None:
			reply = {}

			# 本当はメッセージのしくみの中に組み込みたい...
			MsgID = param.get('MsgID', None)
			if MsgID != None:
				reply['MsgID'] = MsgID

			if cmd == 'get_ball_sts':
				self.req.put( ('get_ball_sts', addr) )
				reply['result'] = 'OK'

			#elif cmd == 'get_ball_pos':
			#	self.req.put( ('get_ball_pos', addr) )
			#	reply['result'] = 'OK'

			else:
				reply['result'] = 'NG'
			self.soBallSensor.sendReply( addr, cmd, reply )

		if not self.res.empty():
			data = self.res.get()
			param = {}
			param['cmd'] = data[0]
			param['sts'] = data[1]
			self.soTeeMain.sendCmd( param )

		#time.sleep(0.01)

	def BallDetectThread(self):
		if Enable_RecVid:
			writer = None

		if Enable_SaveImage:
			save_idx = 0
			while True:
				out_path = os.path.join(OUT_DIR, f"ball_{save_idx:06d}.png")
				if not os.path.exists(out_path):
					break
				save_idx += 1

		ball_crop_size = 100
		club_crop_size = 160
		club_center_size = 130

		with open('TeeSetting.json', 'r',encoding="utf-8") as file:
			info = json.load(file)
			TeePos = info['TeePos']
			ClubPos = info['ClubPos']
			BallSize = info['BallSize']

		#box_center = [(TeePos[0]+TeePos[2]) // 2, (TeePos[1]+TeePos[3]) // 2]
		#self.ball_box = [ box_center[0] - 50, box_center[1] - 50, box_center[0] + 50, box_center[1] + 50 ]

		box_center = [(TeePos[0]+TeePos[2]) // 2, (TeePos[1]+TeePos[3]) // 2]
		self.ball_box = BoxObject(club_crop_size, box_center, ball_crop_size, None, 0)

		self.club_boxes = [ BoxObject(club_crop_size, [ ClubPos[i*2], ClubPos[i*2+1] ], club_crop_size, club_center_size, i+1) for i in range(3) ]

		line_threshold = 10
		last_club_zone = None

		CONF = 0.25		   # 必要に応じて0.1～0.5調整
		model = YOLO('v8n_ncnn_model', task='detect')  # load NCNN model

		CameraName = 'Camera#1'
		camera_info = CameraIO.getInfo( CameraName )
		cap = CameraIO.CameraIO( camera_info )
		cap.start()

		save_index = 0
		image = None
		last_save_time = None

		while self.run:
			data = None
			while True:
				if self.req.empty():
					break
				data = self.req.get()
			orig_img = cap.read()
			if orig_img is not None:
				if Enable_RecVid:
					if writer is None:
						print('rec start')
						width = orig_img.shape[1]
						height = orig_img.shape[0]
						fourcc = cv2.VideoWriter_fourcc(*'mp4v')
						writer = cv2.VideoWriter("video.mp4", fourcc, 30, (width, height))
					writer.write( orig_img )

				doSave = False
				image = orig_img

				cur_time = time.time()
				if last_save_time is None or (cur_time - last_save_time) >= 1:
					doSave = True
				if doSave:
					#cv2.imwrite('club_%d.png' % save_index, image)
					save_index += 1
					last_save_time = cur_time

			if data is None:
				time.sleep(0.01)
				continue

			cmd = data[0]
			if cmd == 'get_ball_sts':
				addr = data[1]
				ball_sts = False
				club_zone = None
				if image is not None:
					print( 'detection start' )
					track_img = np.full((club_crop_size*2, club_crop_size*2, 3), 128, dtype=np.uint8)

					self.ball_box.crop( image, track_img )
					for box in self.club_boxes:
						box.crop( image, track_img )

					start = time.time()
					r = model(track_img, conf=CONF, verbose=False)[0]
					end = time.time()
					print( f'detection end({round(end - start, 1)} sec)' )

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

					#検出結果を4画面に割り振り
					clses = [ 0, 1, 1, 1 ]
					boxes = [ self.ball_box, self.club_boxes[0], self.club_boxes[1], self.club_boxes[2] ]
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

					if Enable_SaveImage:
						#元画像の上に描画
						for i in range(4):
							objs = box_objects[i]
							color = (0, 255, 0)

							if len(objs) > 0:
								obj = objs[0]

								color = (0, 255, 255)
								obj.draw( image, color )

							box = boxes[i]
							if i == 0:
								box_roi = box.roi
							else:
								box_roi = box.roi2
							draw_box(image, box_roi, color)

						cv2.line(image, (TeePos[0], TeePos[1]), (TeePos[2], TeePos[3]), (0, 255, 0), 1)

					if len(box_objects[0]) > 0:
						ball_sts = True

					if len(box_objects[1]) > 0:
						club_zone = 1
					elif len(box_objects[2]) > 0:
						club_zone = 2
					elif len(box_objects[3]) > 0:
						club_zone = 3

					if Enable_SaveImage:
						out_path = os.path.join(OUT_DIR, f"ball_{save_idx:06d}.png")
						cv2.imwrite(out_path, image)
						save_idx += 1

					image = None

				print(f"{ball_sts=}")
				self.res.put( ('ball_sts', ball_sts) )

				print( f'club_zone: {club_zone}' )

				if club_zone != last_club_zone:
					if club_zone is not None:
						self.res.put( ('club_zone', club_zone) )
					last_club_zone = club_zone

			#elif cmd == 'get_ball_pos':
			#	sts = True
			#	print(f"{sts=}")
			#	self.res.put( ('ball_pos', sts) )

			elif cmd == 'quit':
				break

		if Enable_RecVid:
			if writer is not None:
				writer.release()
				print('rec stop')

		cap.stop()

