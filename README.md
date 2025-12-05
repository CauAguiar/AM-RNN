# Projeto: Predição de Doença Cardíaca com RNN

Trabalho da disciplina **Aprendizado de Máquina** (Prof. Geraldo Pereira Rocha Filho) aplicando uma Rede Neural Recorrente (RNN) ao dataset **Heart Failure Prediction** (Kaggle: `fedesoriano/heart-failure-prediction`). O foco foi cobrir o ciclo completo de ML: EDA, pré-processamento, validação cruzada, tuning leve de hiperparâmetros e ensemble.

## Objetivo
Aplicar conceitos de ML em uma base clínica real, comparando variações de pré-processamento e arquiteturas RNN, avaliando desempenho e custo (épocas/tempo) em validação cruzada.

## Base de dados
- Fonte: https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction/data
- 918 amostras, 11 preditores + alvo binário (`HeartDisease`).
- Variáveis clínicas: idade, sexo, dor torácica, pressão, colesterol, frequência máxima, glicemia, ECG, angina induzida por exercício, oldpeak, inclinação do ST.

## Pipeline
1) **EDA**: distribuição das variáveis, correlação/covariância, checagem de outliers e valores impossíveis (ex.: `RestingBP=0`, `Cholesterol=0`).
2) **Limpeza e imputação**:
   - Remoção de 1 linha com `RestingBP=0`.
   - Imputações testadas: multivariada, mediana, KNN e via RandomForest; além do conjunto original para controle.
3) **Codificação e escalonamento**: one-hot para categorias; `MinMaxScaler` nas numéricas dentro do split de treino.
4) **Splits**: K-Fold estratificado (5 folds) compartilhado entre todos os cenários.
5) **Modelo**: RNN `SimpleRNN` + Dropout + BatchNorm + Dense final sigmoid. Duas variantes:
   - `rnn_base`: 64 unidades RNN, Dense 32, dropout 0.16, L2 5e-4, lr=5e-5, 80 épocas máx, paciência 10/5.
   - `rnn_compact`: 32 unidades RNN, Dense 16, dropout 0.20, L2 1e-4, lr=2e-4, 60 épocas máx, paciência 8/4.
6) **Treino**: callbacks `EarlyStopping` + `ReduceLROnPlateau`; cálculo de `class_weight` balanceado; grid de limiar (threshold) para maximizar F1 em cada fold.
7) **Avaliação**: acurácia, precisão, recall, F1, AUC; média e desvio em 5 folds; número médio de épocas.
8) **Ensemble (média de probabilidades)**: carrega modelos salvos por fold (prefixo configurável). Ganho leve de métrica após ajuste de threshold; requer calibrar o `threshold` no conjunto de validação para melhores resultados.

## Principais resultados (5 folds)
Resumo por combinação de imputação e arquitetura:

| Imputação      | Modelo       | Acc mean | F1 mean | AUC mean | Épocas (med) |
|----------------|--------------|---------:|--------:|---------:|-------------:|
| RandomForest   | rnn_compact  | 0.8691   | 0.8842  | 0.9081   | 28.0 |
| RandomForest   | rnn_base     | 0.8680   | 0.8834  | 0.9199   | 43.0 |
| Multivariado   | rnn_base     | 0.8669   | 0.8852  | 0.9181   | 47.0 |
| Multivariado   | rnn_compact  | 0.8604   | 0.8758  | 0.9127   | 35.0 |
| KNN            | rnn_base     | 0.8625   | 0.8809  | 0.9163   | 35.0 |
| KNN            | rnn_compact  | 0.8615   | 0.8820  | 0.9115   | 32.0 |
| Mediana        | rnn_base     | 0.8549   | 0.8729  | 0.9107   | 40.0 |
| Mediana        | rnn_compact  | 0.8560   | 0.8742  | 0.9085   | 33.0 |
| Original       | rnn_base     | 0.4471   | 0.0000  |   —      | 11.0 |
| Original       | rnn_compact  | 0.4471   | 0.0000  |   —      | 9.0  |

Notas:
- As imputações KNN, Multivariada e RandomForest superam o original; RandomForest e Multivariado lideram em AUC/F1.
- Ensemble: melhora sutil após calibrar `threshold`; usar o `threshold` validado.

## Como reproduzir
2. Execute o notebook `RNN.ipynb` na ordem das células.

## Estrutura
- `RNN.ipynb`: EDA, pré-processamento, definição dos datasets imputados, funções de modelo/treino, validação cruzada, plots e ensemble.
- `README.md`: este guia.

