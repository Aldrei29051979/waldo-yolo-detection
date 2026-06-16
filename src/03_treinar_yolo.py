import torch
from ultralytics import YOLO

device = 0 if torch.cuda.is_available() else 'cpu'
print('CUDA disponível:', torch.cuda.is_available())
print('Dispositivo usado:', device)
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))

model = YOLO('yolov8s.pt')
model.train(
    data='/content/waldo_yolo/data.yaml',
    epochs=100,
    imgsz=1280 if torch.cuda.is_available() else 640,
    batch=4,
    device=device,
    patience=30,
    plots=True
)
