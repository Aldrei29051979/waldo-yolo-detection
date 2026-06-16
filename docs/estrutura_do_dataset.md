# Estrutura do dataset

O dataset utiliza o formato de anotação do YOLO. Cada imagem possui um arquivo `.txt` com o mesmo nome da imagem.

Cada linha do arquivo `.txt` representa um objeto anotado:

```text
classe x_centro y_centro largura altura
```

Os valores de posição e tamanho são normalizados entre 0 e 1.

Classes utilizadas:

```text
0: waldo
1: walda
```

A classe Walda não deve ser convertida para Waldo. O projeto trabalha com duas classes reais.

Estrutura esperada no Colab:

```text
/content/waldo_TREINO
/content/waldo_VALIDACAO
```

Estrutura convertida para o padrão YOLO:

```text
/content/waldo_yolo/
    images/
        train/
        val/
    labels/
        train/
        val/
    data.yaml
```
