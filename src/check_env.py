"""Étape 2 — Vérifie que l'environnement est prêt."""
import platform

import cv2
import onnxruntime
import torch
import ultralytics

print("Python       :", platform.python_version())
print("PyTorch      :", torch.__version__, "| CUDA disponible :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU          :", torch.cuda.get_device_name(0))
print("Ultralytics  :", ultralytics.__version__)
print("ONNX Runtime :", onnxruntime.__version__, onnxruntime.get_available_providers())
print("OpenCV       :", cv2.__version__)