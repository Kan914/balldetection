# predict_centers_to_images.py

import time
import BallSensor

if __name__ == "__main__":
	ballSensor = BallSensor.BallSensor()
	ballSensor.start()

	try:
		while True:
			ballSensor.idle()
			time.sleep(0.01)

	except Exception as e:
		print( e )

	ballSensor.stop()
