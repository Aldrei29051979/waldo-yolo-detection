from pathlib import Path

DATASET_YOLO = Path('/content/waldo_yolo')

classes_encontradas = set()
for labels_dir in [DATASET_YOLO / 'labels/train', DATASET_YOLO / 'labels/val']:
    for txt_file in labels_dir.glob('*.txt'):
        for linha in txt_file.read_text(encoding='utf-8').splitlines():
            partes = linha.strip().split()
            if len(partes) == 5:
                classes_encontradas.add(int(partes[0]))

print('Classes encontradas nos TXT:', sorted(classes_encontradas))

conteudo_yaml = f'''path: {DATASET_YOLO}
train: images/train
val: images/val

names:
  0: waldo
  1: walda
'''

yaml_path = DATASET_YOLO / 'data.yaml'
yaml_path.write_text(conteudo_yaml, encoding='utf-8')
print('Arquivo criado:', yaml_path)
print(conteudo_yaml)
