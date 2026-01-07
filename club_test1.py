# predict_centers_to_images.py
import os
import cv2
import CameraIO
import ClubZone
import time

Enable_Draw = True
Enable_ShowImage = True
Enable_SaveImage = False
Enable_SaveText = False

# --- 設定 ---
OUT_DIR   = r"centers_out"			  # 結果画像保存フォルダ

CONF = 0.25		   # 必要に応じて0.1～0.5調整

# --- 実行 ---
os.makedirs(OUT_DIR, exist_ok=True)

frame_idx = 0

CameraName = 'Camera#2'
camera_info = CameraIO.getInfo( CameraName )
cap = CameraIO.CameraIO( camera_info )
cap.start()

club_zone = ClubZone.ClubZone()

def print_label(cls,rc,file):
	st = '{cls} {pt[0]} {pt[1]} {pt[2]} {pt[3]}'
	print(st, file=file)

while True:
	if Enable_ShowImage:
		key = cv2.waitKey(1)
		if key == ord('q') or key == 27:
			print('quit')
			break

	img = cap.read()
	if img is None:
		#print('EOF')
		#break
		time.sleep(0.01)
		continue
	#print( f'frame_idx: {frame_idx}' )

	image = img
	ret = club_zone.update(image)
	if ret is not None:
		print( f'club_zone: {ret}' )

	if Enable_Draw:
		club_zone.draw( image )

	if Enable_SaveImage:
		out_path = os.path.join(OUT_DIR, f"ball_{frame_idx:06d}.png")
		cv2.imwrite(out_path, img)

	if Enable_SaveText:
		txt_path = os.path.join( OUT_DIR, f"ball_{frame_idx:06d}.txt" )
		file = open(txt_path, mode="w", encoding='utf8')
		for roi in objects:
			print_label( 0, [ roi[0] / w, roi[1] / h, roi[2] / w, roi[3] / h ], file )
		file.close()

	if Enable_ShowImage:
		cv2.imshow('image', img)

	frame_idx += 1

cap.stop()
