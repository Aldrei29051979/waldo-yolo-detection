from pathlib import Path
from ultralytics import YOLO
from PIL import Image
import matplotlib.pyplot as plt

model = YOLO('/content/runs/detect/train/weights/best.pt')

model.predict(
    source='/content/waldo_yolo/images/val',
    conf=0.10,
    save=True,
    save_txt=True,
    save_conf=True
)

pasta_resultado = Path('/content/runs/detect/predict')
imagens = sorted([p for p in pasta_resultado.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png']])

for img_path in imagens[:10]:
    img = Image.open(img_path)
    plt.figure(figsize=(14, 10))
    plt.imshow(img)
    plt.axis('off')
    plt.title(img_path.name)
    plt.show()
