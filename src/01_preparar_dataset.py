from pathlib import Path
import shutil

PASTA_TREINO = Path('/content/waldo_TREINO')
PASTA_VALIDACAO = Path('/content/waldo_VALIDACAO')
DATASET_YOLO = Path('/content/waldo_yolo')

for subpasta in ['images/train', 'images/val', 'labels/train', 'labels/val']:
    (DATASET_YOLO / subpasta).mkdir(parents=True, exist_ok=True)

def copiar_arquivos(origem: Path, destino_img: Path, destino_lbl: Path) -> None:
    imagens = []
    for ext in ('*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG'):
        imagens.extend(origem.glob(ext))

    for img_path in imagens:
        txt_path = origem / f'{img_path.stem}.txt'
        if txt_path.exists():
            shutil.copy2(img_path, destino_img / img_path.name)
            shutil.copy2(txt_path, destino_lbl / txt_path.name)
        else:
            print(f'Aviso: imagem sem arquivo TXT correspondente: {img_path.name}')

copiar_arquivos(PASTA_TREINO, DATASET_YOLO / 'images/train', DATASET_YOLO / 'labels/train')
copiar_arquivos(PASTA_VALIDACAO, DATASET_YOLO / 'images/val', DATASET_YOLO / 'labels/val')

print('Dataset YOLO organizado em:', DATASET_YOLO)
print('Imagens treino:', len(list((DATASET_YOLO / 'images/train').glob('*'))))
print('Labels treino:', len(list((DATASET_YOLO / 'labels/train').glob('*.txt'))))
print('Imagens validação:', len(list((DATASET_YOLO / 'images/val').glob('*'))))
print('Labels validação:', len(list((DATASET_YOLO / 'labels/val').glob('*.txt'))))
