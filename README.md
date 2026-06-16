# Detecção de Waldo e Walda com YOLO

## 1. Apresentação do projeto

Este repositório apresenta um projeto de Visão Computacional voltado para a detecção automática dos personagens Waldo e Walda em imagens complexas, inspiradas no desafio visual conhecido como Onde Está o Wally.

O objetivo principal é treinar um modelo YOLO para localizar, por meio de caixas delimitadoras, a posição dos personagens em imagens com grande quantidade de pessoas, objetos, cores e ruídos visuais.

O projeto foi desenvolvido em Python, com execução planejada principalmente no Google Colab, utilizando a biblioteca Ultralytics YOLO.

## 2. Problema abordado

As imagens utilizadas neste projeto possuem cenas visualmente carregadas. Em muitos casos, Waldo ou Walda aparecem pequenos, parcialmente escondidos ou cercados por elementos muito parecidos, como roupas listradas, personagens com cores semelhantes e ambientes com grande densidade de informação.

Por esse motivo, o problema não é apenas detectar uma pessoa comum. Trata-se de um caso de detecção de objetos pequenos em cenas densas, conhecido em Visão Computacional como small object detection e crowded scene detection.

## 3. Objetivo

O objetivo do projeto é construir um pipeline capaz de:

1. Organizar imagens e anotações no formato aceito pelo YOLO.
2. Criar o arquivo `data.yaml` com as classes corretas.
3. Treinar um modelo YOLO para reconhecer Waldo e Walda.
4. Validar o desempenho do modelo por métricas quantitativas.
5. Gerar imagens de saída com as previsões desenhadas, permitindo análise visual dos acertos e erros.

## 4. Classes do projeto

O projeto possui duas classes:

```text
0: waldo
1: walda
```

Essa separação é importante porque algumas imagens contêm apenas Waldo, outras apenas Walda, e outras podem conter ambos. Portanto, Walda não deve ser tratada como Waldo.

## 5. Organização do repositório

```text
waldo-yolo-detection/
    README.md
    requirements.txt
    .gitignore

    src/
        01_preparar_dataset.py
        02_criar_yaml.py
        03_treinar_yolo.py
        04_validar_modelo.py
        05_predizer_e_visualizar.py

    notebooks/
        uc_xvi_modelo_yolo_dataset_waldo_wally.py

    data/
        raw/
        processed/

    outputs/
        predicoes/
        metricas/

    docs/
        estrutura_do_dataset.md

    models/
```

## 6. Observação sobre os dados

Os arquivos originais de dataset podem ser grandes e, por isso, não devem ser versionados diretamente no GitHub quando ultrapassarem os limites da plataforma.

A estrutura `data/raw/` foi mantida no projeto para indicar onde os dados devem ser colocados localmente ou no ambiente do Colab.

No Colab, as pastas esperadas são:

```text
/content/waldo_TREINO
/content/waldo_VALIDACAO
```

Cada pasta deve conter as imagens `.jpg`, `.jpeg` ou `.png` e os respectivos arquivos `.txt` de anotação no formato YOLO.

## 7. Formato das anotações

Cada imagem deve ter um arquivo `.txt` com o mesmo nome. Exemplo:

```text
7.jpg
7.txt
```

Cada linha do arquivo `.txt` segue o padrão:

```text
classe x_centro y_centro largura altura
```

Exemplo:

```text
0 0.235301 0.127841 0.036456 0.054569
1 0.867556 0.189793 0.011563 0.017197
```

O primeiro número indica a classe. Os demais valores representam a posição e o tamanho da caixa, normalizados entre 0 e 1.

## 8. Preparação do ambiente

No Google Colab, recomenda-se ativar a GPU antes de iniciar o treinamento:

```text
Ambiente de execução > Alterar tipo de ambiente de execução > GPU
```

Em seguida, é possível verificar se a GPU está ativa:

```python
import torch

print(torch.cuda.is_available())
print(torch.cuda.device_count())

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
else:
    print('GPU não está ativa.')
```

## 9. Instalação das dependências

No Colab ou em ambiente local, instalar as dependências com:

```bash
pip install -r requirements.txt
```

Ou diretamente:

```bash
pip install ultralytics opencv-python pillow matplotlib numpy pandas pyyaml
```

## 10. Etapas de execução

### 10.1 Preparar o dataset

O script abaixo copia as imagens e anotações para a estrutura esperada pelo YOLO:

```bash
python src/01_preparar_dataset.py
```

Estrutura criada:

```text
/content/waldo_yolo/
    images/train
    images/val
    labels/train
    labels/val
```

### 10.2 Criar o arquivo YAML

```bash
python src/02_criar_yaml.py
```

Esse script cria o arquivo:

```text
/content/waldo_yolo/data.yaml
```

Com o seguinte conteúdo:

```yaml
path: /content/waldo_yolo
train: images/train
val: images/val

names:
  0: waldo
  1: walda
```

### 10.3 Treinar o modelo

```bash
python src/03_treinar_yolo.py
```

O modelo sugerido para uma etapa mais robusta é o `yolov8s.pt`. Em GPU, recomenda-se utilizar imagem maior, como `imgsz=1280`, pois Waldo e Walda costumam aparecer pequenos nas imagens.

Em CPU, o treinamento ainda funciona, mas será mais lento. Nesse caso, recomenda-se reduzir o tamanho da imagem para `imgsz=640`.

### 10.4 Validar o modelo

```bash
python src/04_validar_modelo.py
```

A validação gera métricas como precisão, recall, mAP50 e mAP50-95.

### 10.5 Gerar predições visuais

```bash
python src/05_predizer_e_visualizar.py
```

Esse script gera imagens com as caixas previstas pelo modelo, permitindo verificar visualmente onde o modelo encontrou Waldo ou Walda.

## 11. Métricas obtidas em execução preliminar

Em uma execução inicial com YOLOv8n, utilizando CPU, foram obtidos os seguintes resultados gerais na validação:

```text
Imagens de validação: 17
Instâncias na validação: 24
Precisão geral: 0.479
Recall geral: 0.258
mAP50 geral: 0.205
mAP50-95 geral: 0.0904
```

Por classe:

```text
waldo:
    precisão: 0.560
    recall: 0.316
    mAP50: 0.312
    mAP50-95: 0.132

walda:
    precisão: 0.398
    recall: 0.200
    mAP50: 0.099
    mAP50-95: 0.049
```

Esses resultados indicam que o modelo começou a aprender o padrão visual de Waldo, mas ainda apresenta dificuldade para localizar todos os personagens, principalmente Walda, que possui menos exemplos anotados.

## 12. Interpretação das métricas

Precisão indica, entre as detecções feitas pelo modelo, quantas estavam corretas.

Recall indica, entre todos os personagens existentes nas imagens, quantos o modelo conseguiu encontrar.

mAP50 indica a qualidade geral das detecções considerando uma sobreposição mínima de 50 por cento entre a caixa prevista e a caixa real.

mAP50-95 é uma métrica mais rígida, pois avalia a qualidade das caixas em vários níveis de sobreposição.

No contexto deste projeto, o recall é especialmente importante, pois o objetivo é evitar que o modelo deixe de encontrar Waldo ou Walda.

## 13. Avaliação visual

Além das métricas, a avaliação visual é fundamental. O modelo pode gerar imagens com caixas delimitadoras e nível de confiança.

Exemplo de saída:

```text
waldo 0.66
```

Isso significa que o modelo classificou aquela região como Waldo com confiança de 66 por cento.

As imagens de exemplo estão na pasta:

```text
outputs/predicoes/
```

## 14. Principais dificuldades encontradas

O projeto apresenta algumas dificuldades naturais:

1. Waldo e Walda geralmente aparecem pequenos em relação ao tamanho total da imagem.
2. As imagens possuem muitos objetos e personagens parecidos.
3. Há alto nível de ruído visual.
4. A quantidade de imagens anotadas ainda é pequena.
5. A classe Walda possui menos exemplos do que a classe Waldo.
6. O treinamento em CPU é lento e limita testes com imagens maiores.

## 15. Melhorias futuras

Algumas melhorias recomendadas para próximas versões:

1. Aumentar a quantidade de imagens anotadas.
2. Equilibrar melhor as classes Waldo e Walda.
3. Utilizar GPU para treinamento.
4. Testar modelos maiores, como YOLOv8s e YOLOv8m.
5. Treinar com `imgsz=1280` ou superior.
6. Dividir imagens grandes em recortes menores antes do treinamento.
7. Utilizar técnica de sliding window para varrer imagens em alta resolução.
8. Aplicar SAHI para detecção de objetos pequenos.
9. Comparar resultados entre YOLOv8n, YOLOv8s e YOLOv8m.
10. Criar uma etapa final de revisão visual das predições.

## 16. Por que utilizar YOLO

YOLO é uma família de modelos de detecção de objetos que permite localizar e classificar objetos em imagens. Ele é adequado para este projeto porque consegue prever, em uma única etapa, a classe do objeto e sua posição na imagem.

No caso deste projeto, o YOLO recebe uma imagem e retorna caixas delimitadoras indicando onde acredita que Waldo ou Walda estejam localizados.

## 17. Conclusão

O projeto demonstrou que é possível iniciar a detecção automática de Waldo e Walda com YOLO, mesmo com um conjunto de dados pequeno. Os resultados preliminares mostram aprendizado inicial, mas também evidenciam a necessidade de ampliar o dataset, melhorar o equilíbrio entre as classes e utilizar estratégias específicas para objetos pequenos.

A evolução natural do projeto envolve treinamento em GPU, uso de imagens em maior resolução, recorte das imagens grandes e comparação entre diferentes tamanhos de modelos YOLO.
