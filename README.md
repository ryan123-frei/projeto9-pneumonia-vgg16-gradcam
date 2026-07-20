# Classificação de Pneumonia em Radiografias de Tórax com VGG16 e Grad-CAM

**Projeto 9 — Redes Neurais Convolucionais** (Módulo III — Inteligência Artificial)
IFPI Campus Corrente — Curso de Análise e Desenvolvimento de Sistemas
Professor: Igor Bezerra Reis

## 1. Aluno

**Ryan Freitas de Sousa**

## 2. Descrição do problema

Classificação binária de radiografias de tórax entre **NORMAL** e **PNEUMONIA**, uma tarefa de apoio ao
diagnóstico médico em que o exame de imagem é analisado por um modelo de aprendizado profundo para
indicar a presença ou ausência de sinais radiográficos de pneumonia.

## 3. Objetivo

Treinar e comparar duas estratégias de *transfer learning* com a arquitetura **VGG16** — (1) extração
de características com o backbone convolucional congelado e (2) ajuste fino (*fine-tuning*) das últimas
camadas convolucionais — avaliando-as com métricas adequadas ao contexto clínico (acurácia, precisão,
sensibilidade, especificidade, F1-score, curva ROC e AUC). O modelo com melhor desempenho é então
submetido a uma análise de interpretabilidade com **Grad-CAM**, gerando mapas de ativação para exemplos
classificados corretamente, falsos positivos e falsos negativos.

## 4. Dataset

**Chest X-Ray Images (Pneumonia)** (Kermany et al.), disponível no Kaggle:
<https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia>

- 5.856 radiografias de tórax pediátricas em 2 classes (NORMAL / PNEUMONIA);
- Desbalanceamento: ~3x mais imagens de PNEUMONIA que de NORMAL;
- O `val/` original tem apenas 16 imagens; o notebook realiza um **reparticionamento estratificado
  80/10/10** (unindo `train/`+`val/` originais), preservando o `test/` original intocado para
  comparação justa entre experimentos.

## 5. Arquitetura utilizada

**VGG16** (Simonyan & Zisserman, 2014), pré-treinada na ImageNet, com a camada de classificação (*top*)
original removida e substituída por `GlobalAveragePooling2D` → `Dense(256, relu)` → `Dropout(0.5)` →
`Dense(1, sigmoid)`. Ver explicação detalhada na Seção 5 do notebook e na Seção 2.1/3.4 do artigo.

## 6. Tecnologias e bibliotecas

- Python 3.10+
- TensorFlow / Keras (`tensorflow.keras.applications.VGG16`)
- scikit-learn (métricas)
- matplotlib / seaborn (visualizações, incluindo Grad-CAM)
- pandas / numpy
- Jupyter Notebook

Lista completa e versões em [`requirements.txt`](requirements.txt).

## 7. Instruções para obtenção do dataset

1. Crie uma conta gratuita no [Kaggle](https://www.kaggle.com) (se ainda não tiver).
2. Baixe o dataset manualmente em
   <https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia> **ou** use `kagglehub`
   (célula já preparada na Seção 2 do notebook):
   ```python
   import kagglehub
   path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
   ```
3. Extraia/posicione a pasta `chest_xray/` na raiz do repositório (mesmo nível do notebook), com a
   estrutura original do dataset:
   ```
   chest_xray/
   ├── train/{NORMAL,PNEUMONIA}/
   ├── val/{NORMAL,PNEUMONIA}/
   └── test/{NORMAL,PNEUMONIA}/
   ```
   > O dataset **não é versionado** no repositório (~1.2 GB) — ver `.gitignore`.

## 8. Instruções de instalação

```bash
git clone <URL-do-seu-repositorio>
cd <nome-do-repositorio>

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

> **Recomendação:** treinar com GPU (Google Colab, Kaggle Notebooks ou GPU local). Em CPU o treinamento
> funciona, porém é consideravelmente mais lento.

## 9. Instruções de execução

```bash
jupyter notebook notebooks/pneumonia_vgg16_gradcam.ipynb
```

Execute as células em ordem, de cima para baixo. O notebook está organizado em 12 partes: introdução,
configuração, download/verificação do dataset, reparticionamento e EDA, pipeline de dados, arquitetura
(com explicação da VGG16), Experimento 1, Experimento 2, curvas de treinamento, avaliação/comparação,
exemplos de acertos/erros, Grad-CAM (aplicado ao melhor modelo) e discussão final.

## 10. Descrição dos experimentos

| # | Experimento | Configuração | O que varia |
|---|---|---|---|
| 1 | Feature Extraction | Backbone VGG16 **totalmente congelado**; treina-se apenas o classificador denso adicionado | LR = 1e-3, até 15 épocas |
| 2 | Fine-Tuning | Backbone com **último bloco convolucional (`block5`) descongelado**, partindo dos pesos do Experimento 1 | LR = 1e-5, até 10 épocas |

Ambos usam os mesmos splits de treino/validação/teste, mesma função de perda (*binary cross-entropy*),
otimizador Adam, `class_weight` para compensar o desbalanceamento, e os mesmos callbacks
(`EarlyStopping` por AUC de validação, `ReduceLROnPlateau`).

## 11. Principais resultados

| Modelo                          | Acurácia | Precisão | Sensibilidade | Especificidade | F1-score | AUC-ROC |
|-----------------------------------|:--------:|:--------:|:--------------:|:---------------:|:--------:|:-------:|
| Exp. 1 — Feature Extraction        |   0,64   |   0,98   |      0,43       |       0,98       |   0,60   |  0,895  |
| Exp. 2 — Fine-Tuning                |   0,78   |   0,85   |      0,79       |       0,76       |   0,82   |  0,874  |

*(Precisão, sensibilidade e F1 calculados para a classe PNEUMONIA.)*

**Melhor modelo por AUC (usado no Grad-CAM):** Experimento 1 (Feature Extraction) — 0,895 de AUC-ROC.

⚠️ **Observação importante:** apesar da AUC mais alta, o Experimento 1 tem sensibilidade muito baixa
(0,43), ou seja, deixa passar mais da metade dos casos reais de pneumonia. O Experimento 2, com AUC
levemente menor, tem desempenho bem mais equilibrado (sensibilidade de 0,79). Essa é uma das principais
discussões do artigo: **AUC alta não significa, sozinha, que o modelo é o melhor na prática clínica.**

## 12. Estrutura do repositório

```
.
├── notebooks/
│   └── pneumonia_vgg16_gradcam.ipynb   # código completo (dados, treino, avaliação, Grad-CAM)
├── artigo/
│   ├── artigo.tex                       # artigo científico (formato SBC) — código-fonte LaTeX
│   └── artigo.pdf                       # artigo científico compilado (7 páginas)
├── results/                             # saídas geradas ao rodar o notebook (métricas, .keras, figuras)
├── requirements.txt                     # dependências Python
├── .gitignore
└── README.md
```

## 13. Referências

- SIMONYAN, K.; ZISSERMAN, A. *Very Deep Convolutional Networks for Large-Scale Image Recognition*.
  arXiv:1409.1556, 2014.
- SELVARAJU, R. R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
  Localization*. ICCV, 2017.
- KERMANY, D. S. et al. *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep
  Learning*. Cell, v. 172, n. 5, 2018. (artigo original do dataset)
- RAJPURKAR, P. et al. *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep
  Learning*. arXiv:1711.05225, 2017.
- Documentação oficial do TensorFlow/Keras: <https://www.tensorflow.org/api_docs>

Ver lista completa no artigo (`artigo/artigo.pdf`, Seção "Referências").

## 14. Link para o artigo em PDF

[`artigo/artigo.pdf`](artigo/artigo.pdf)

## Licença

Uso acadêmico, no âmbito da disciplina de Inteligência Artificial (Módulo III — IFPI Campus Corrente).
