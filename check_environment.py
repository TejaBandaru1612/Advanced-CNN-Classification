import tensorflow as tf
import numpy as np
import cv2

print("TensorFlow Version:", tf.__version__)
print("NumPy Version:", np.__version__)
print("OpenCV Version:", cv2.__version__)

print("\nGPU Available:", tf.config.list_physical_devices('GPU'))

print("\nEnvironment Setup Successful!")
