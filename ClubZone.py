#!/usr/bin/env python3
import cv2
import numpy as np
import json, os
import time

#Enable_ShowImage = True

# ----------------------------
# Polygon JSON helpers
# ----------------------------
def load_poly_json(path, cur_w=None, cur_h=None):
	"""
	polygons.json 로드. 저장된 image_w/h와 현재 프레임 크기가 다르면 좌표 스케일링.
	return: polygons(list[list[(x,y)]])
	"""
	with open(path, "r", encoding="utf-8") as f:
		data = json.load(f)

	polys = data.get("polygons", []) or []
	sw = data.get("image_w", None)
	sh = data.get("image_h", None)

	# scale if needed
	if cur_w and cur_h and sw and sh and (sw != cur_w or sh != cur_h):
		sx = cur_w / float(sw)
		sy = cur_h / float(sh)
		new_polys = []
		for p in polys:
			new_polys.append([(int(round(x*sx)), int(round(y*sy))) for x,y in p])
		polys = new_polys

	return polys

# ----------------------------
# Detection helpers
# ----------------------------
def build_polygon_masks(shape_hw, polys):
	h, w = shape_hw
	masks = []
	union = np.zeros((h, w), np.uint8)
	for p in polys:
		m = np.zeros((h, w), np.uint8)
		pts = np.array(p, np.int32).reshape(-1,1,2)
		cv2.fillPoly(m, [pts], 255)
		masks.append(m)
		union = cv2.bitwise_or(union, m)
	return masks, union

def pick_polygon_by_overlap(blob_mask, poly_masks, min_overlap=50):
	best_i = None
	best_area = 0
	for i, pm in enumerate(poly_masks):
		overlap = cv2.bitwise_and(blob_mask, pm)
		a = int(cv2.countNonZero(overlap))
		if a > best_area:
			best_area = a
			best_i = i
	if best_area >= min_overlap:
		return best_i
	return None

class ClubZone:
	def __init__(self):
		self.poly_json = "polygons.json"
		#self.mode = "diff"
		self.mode = "mog2"
		self.th = 18
		self.min_area = 300
		self.min_overlap = 80
		self.stable = 4
		self.prev_gray = None

		# 검출 모드: json 로드
		if not os.path.exists(self.poly_json):
			print("No polygons.json. Run with --edit_poly first.")

		self.polys = None

		#self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		self.bg = None
		if self.mode == "mog2":
			self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=16, detectShadows=False)

		self.cur_poly = None
		self.cand_poly = None
		self.stable_cnt = 0

		self.PRESS_SEC = 1.5

		self.push_count = 0
		self.press_poly = None
		self.press_start_ts = None
		self.press_fired = False

	def draw(self,img):
		color = (240, 240, 35)
		for pol in self.polys:
			pt0 = pol[-1]
			for pt in pol:
				cv2.line(img, pt0, pt, color, 1)
				pt0 = pt

	def update(self,frame):
		h, w = frame.shape[:2]

		if self.polys is None:
			self.polys = load_poly_json(self.poly_json, cur_w=w, cur_h=h)
			if not self.polys:
				print("No polygons in json. Run with --edit_poly first.")

			self.zone_push_counts = [0] * len(self.polys)
			self.poly_masks, self.union_mask = build_polygon_masks((h, w), self.polys)
			#if Enable_ShowImage:
			#	cv2.imshow('union_mask', self.union_mask)

		now = time.time()

		if self.mode == "diff":
			gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
			if self.prev_gray is None:
				self.prev_gray = gray
				return None

			diff = cv2.absdiff(self.prev_gray, gray)
			diff = cv2.GaussianBlur(diff, (5,5), 0)
			_, motion = cv2.threshold(diff, self.th, 255, cv2.THRESH_BINARY)
			self.prev_gray = gray
		else:
			fg = self.bg.apply(frame)
			motion = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]

		motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, np.ones((3,3),np.uint8), iterations=1)
		motion = cv2.dilate(motion, np.ones((5,5),np.uint8), iterations=1)

		#if Enable_ShowImage:
		#	cv2.imshow('fg', fg)
		#	cv2.imshow('motion', motion)

		# ✅ 폴리곤 union 밖은 무시
		motion_in = cv2.bitwise_and(motion, self.union_mask)

		area = int(cv2.countNonZero(motion_in))
		poly_idx = None
		if area >= self.min_area:
			poly_idx = pick_polygon_by_overlap(motion_in, self.poly_masks, min_overlap=self.min_overlap)

		if poly_idx is None:
			self.cand_poly = None
			self.stable_cnt = 0
		else:
			if self.cand_poly != poly_idx:
				self.cand_poly = poly_idx
				self.stable_cnt = 1
			else:
				self.stable_cnt += 1

			if self.stable_cnt >= self.stable and self.cur_poly != self.cand_poly:
				self.cur_poly = self.cand_poly
				print(self.cur_poly + 1)  # 1,2,3...

		zone_no = None
		if self.cur_poly is None:
			self.press_poly = None
			self.press_start_ts = None
			self.press_fired = False

		else:
			if self.press_poly != self.cur_poly:
				# 다른 폴리곤으로 바뀌면 새로 누르기 시작
				self.press_poly = self.cur_poly
				self.press_start_ts = now
				self.press_fired = False

			else:
				# 같은 폴리곤 유지 중
				if (not self.press_fired) and (self.press_start_ts is not None) and ((now - self.press_start_ts) >= self.PRESS_SEC):
					self.push_count += 1
					self.press_fired = True

					zone_no = (self.press_poly + 1)  # ✅ 눌린 존 번호(1부터)
					self.zone_push_counts[self.press_poly] += 1

					# ✅ 표시 문구(원하는 형태로 골라 쓰기)
					# msg_text = f"ZONE {zone_no} PUSH"						 # 존만 표시
					#msg_text = f"ZONE {zone_no} PUSH  ({self.zone_push_counts[self.press_poly]})"  # 존 + 그 존의 누적 횟수
					# msg_text = f"ZONE {zone_no} PUSH  (TOTAL {self.push_count})"   # 존 + 전체 누적
		return zone_no

