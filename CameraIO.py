#!/usr/bin/env python
#coding:utf-8

import os
import sys

import json
import numpy as np
import cv2
import glob
import time
import math

print( f'{sys.platform=}' )
if sys.platform == "linux":
	from picamera2 import Picamera2

import queue
import threading

info = {}
with open('CameraIO.json', 'r',encoding="utf-8") as file:
	info = json.load(file)

baseTime = time.time()

def getInfo(name):
	global info
	return info.get( name, None )

def imread(fname):
	n = np.fromfile(fname, np.uint8)
	#img = cv2.imdecode( n, cv2.IMREAD_COLOR ) #(H,W,3)
	img = cv2.imdecode( n, cv2.IMREAD_UNCHANGED )
	#print( fname )
	#print( img.shape )
	return img

class CameraIO():
	def __init__(self,camera_info):
		self.ImageFiles = []
		self.ImageIndex = -1
		self.MovieIndex = -1
		self.cap = None
		self.realtime = True
		self.loop = False
		self.fps = 10
		self.FPSTime = 0
		self.NumGrab = 0
		self.lastConnectTime = 0

		self.img = None
		self.grab_frames = 0
		self.run = False
		self.ImageSize = None

		self.type = camera_info.get('type', '')
		if self.type == 'movie':
			folder = camera_info.get('folder', '.')
			prefix = camera_info.get('prefix', '')
			self.realtime = camera_info.get('realtime', False)
			self.loop = camera_info.get('loop', self.loop)
			files = glob.glob( os.path.join( folder, '*.mp4' ) )
			for path in files:
				fname = os.path.basename( path )
				if fname.startswith(prefix):
					self.ImageFiles.append( path )
					#st, ext = os.path.splitext( fname )
			print( self.ImageFiles )
			self.ImageSize = camera_info.get('ImageSize', None)

		elif self.type == 'image':
			folder = camera_info.get('folder', '.')
			prefix = camera_info.get('prefix', '')
			self.realtime = False
			ext = camera_info.get('ext', '*')
			files = glob.glob( os.path.join( folder, prefix + '*.' + ext ) )
			#print( files )
			self.ImageFiles =  sorted(files)
			self.loop = camera_info.get('loop', self.loop)

		elif self.type == 'cctv':
			self.ImageFiles.append( camera_info.get('url', '') )
			self.ImageSize = camera_info.get('ImageSize', None)

		elif self.type == 'picam':
			self.realtime = False
			# ImageSize를 반드시 여기서 받아두기 (None 방지)
			self.ImageSize = camera_info.get('ImageSize', (640, 400))
			if self.ImageSize is None:
				self.ImageSize = (640, 400)

			w, h = self.ImageSize
			if (w, h) == (640, 480):
				w, h = (640, 400)
				self.ImageSize = (w, h)

			target_fps = int(camera_info.get("fps", 30))
			frame_us = int(1_000_000 / max(1, target_fps))

			exposure_us = int(camera_info.get("ExposureTime", min(5000, frame_us - 100)))
			gain = float(camera_info.get("AnalogueGain", 1.0))

			self._picam_buffer_count = int(camera_info.get("buffer_count", 6))
			self._picam_ctrls = {
				"AeEnable": True
				#"FrameDurationLimits": (frame_us, frame_us),
				#"ExposureTime": max(1, min(exposure_us, frame_us - 100)),
				#"AnalogueGain": gain,
			}

			# 여기서는 cam.start() 하지 말 것!
			self.cap = None

	def open_(self):
		if self.type == 'movie':
			if len(self.ImageFiles) != 0:
				self.ImageIndex = -1
				self.MovieIndex = 0
				print(f'open {self.ImageFiles[0]}')
				self.cap = cv2.VideoCapture( self.ImageFiles[0] )
				self.org_fps = self.cap.get( cv2.CAP_PROP_FPS )
				self.fps = self.org_fps

				sendTime = time.time() - baseTime
				self.frame_offset = int(sendTime * self.org_fps)

		elif self.type == 'image':
			self.ImageIndex = 0

		elif self.type == 'cctv':
			#print('connect to ' + self.ImageFiles[0])
			self.cap = cv2.VideoCapture( self.ImageFiles[0] )
			self.fps = self.cap.get( cv2.CAP_PROP_FPS )
			self.lastConnectTime = time.time()

		elif self.type == 'picam':
			if self.cap is None:
				cam = Picamera2()
				cfg = cam.create_video_configuration(
					main={"format": "RGB888", "size": self.ImageSize},
					raw=None,
					buffer_count=self._picam_buffer_count,
				)
				cam.configure(cfg)
				cam.set_controls(self._picam_ctrls)
				cam.start()
				self.cap = cam

		self.FPSTime = time.time()
		self.NumGrab = 0

	def close_(self):
		if self.type == 'movie':
			if self.cap != None:
				self.cap.release()
				self.cap = None

		elif self.type == 'cctv':
			if self.cap != None:
				self.cap.release()
				self.cap = None

		elif self.type == 'picam':
			if self.cap != None:
				self.cap.stop()
				self.cap.close()
				self.cap = None

	def read_(self):
		image = None

		if self.type == 'movie':
			if self.cap != None:
				sendTime = time.time() - baseTime
				curFrame = int(sendTime * self.org_fps) - self.frame_offset

				if curFrame != self.ImageIndex:
					self.ImageIndex = curFrame
					ret, image = self.cap.read()
					if ret:
						if self.ImageSize is not None:
							image = cv2.resize(image, self.ImageSize)
					else:
						self.cap.release()
						self.MovieIndex += 1
						if self.MovieIndex >= len(self.ImageFiles):
							if not self.loop:
								return None
							self.MovieIndex = 0
						print(f'open {self.ImageFiles[self.MovieIndex]}')
						self.cap = cv2.VideoCapture( self.ImageFiles[self.MovieIndex] )
						self.org_fps = self.cap.get( cv2.CAP_PROP_FPS )
						self.fps = self.org_fps

						ret, image = self.cap.read()
						if ret:
							if self.ImageSize is not None:
								image = cv2.resize(image, self.ImageSize)
						curFrame = 0

						sendTime = time.time() - baseTime
						self.frame_offset = int(sendTime * self.org_fps)
						self.ImageIndex = 0

		elif self.type == 'image':
			num = len(self.ImageFiles)
			if self.ImageIndex < num:
				image = imread( self.ImageFiles[self.ImageIndex] )
				self.ImageIndex += 1

		elif self.type == 'cctv':
			if self.cap != None:
				self.cap.grab()
				ret, image = self.cap.retrieve()
				curTime = time.time()
				if ret:
					#print( image.shape )
					if self.ImageSize is not None:
						image = cv2.resize(image, self.ImageSize)
					self.lastConnectTime = curTime
				else:
					if curTime - self.lastConnectTime >= 10:
						print('reconnect...')
						self.cap.open( self.ImageFiles[0] )  # re-open stream if signal was lost
						#self.cap.release()
						#self.cap = cv2.VideoCapture( self.ImageFiles[0] )
						self.lastConnectTime = time.time()
					image = None

		elif self.type == 'picam':
			if self.cap != None:
				image = self.cap.capture_array()

		if image is not None:
			self.NumGrab += 1

		curTime = time.time()
		sendTime = curTime - self.FPSTime
		if sendTime >= 1:
			self.fps = self.NumGrab / sendTime
			self.FPSTime = curTime
			self.NumGrab = 0

		return image

	def GrabThread_(self):
		while self.run:
			img = self.read_()
			if img is not None:
				self.img = img
				self.grab_frames += 1

			time.sleep(0.0)  # wait time

	# 映像入力開始
	def start(self):
		self.open_()
		if self.realtime:
			# grabスレッド開始
			self.run = True
			self.thread = threading.Thread( target=self.GrabThread_, daemon=True )
			self.thread.start()

	# 映像入力終了
	def stop(self):
		if self.realtime:
			# grabスレッド終了
			self.run = False
			self.thread.join()
		self.close_()

	# image取得
	def read(self):
		img = None
		if self.realtime:
			img = self.img

		else:
			img = self.read_()
			if img is not None:
				self.grab_frames += 1
		return img

	def reboot(self):
		pass
