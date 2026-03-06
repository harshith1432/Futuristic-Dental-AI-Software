import cv2
import numpy as np
import json
import sys
from backend.ai_model import analyze_dental_image

print("Creating dummy image...")
dummy_img = np.zeros((800, 800, 3), dtype=np.uint8)
cv2.rectangle(dummy_img, (200, 200), (600, 600), (220, 220, 220), -1)
cv2.imwrite("dummy_test.jpg", dummy_img)

print("Running untrained PyTorch model inference on dummy picture...")
try:
    result = analyze_dental_image("dummy_test.jpg")
    print("\nSUCCESS! Model Output Pipeline JSON:")
    print(json.dumps(result, indent=4))
except Exception as e:
    print(f"\nERROR running inference: {e}")
    sys.exit(1)
