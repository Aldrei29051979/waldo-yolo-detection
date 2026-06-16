from ultralytics import YOLO

model = YOLO('/content/runs/detect/train/weights/best.pt')
metrics = model.val(
    data='/content/waldo_yolo/data.yaml',
    plots=True
)
print(metrics)
