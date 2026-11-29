# ecg-arrhythmia-classification-lstm
Classificação de batimentos cardíacos (ECG) e detecção de arritmias com redes neurais LSTM na base MIT-BIH, comparando ponderação de classes e reamostragem balanceada nos cenários binário e multiclasse.
# Classificação de Batimentos Cardíacos (ECG) e Detecção de Arritmias com LSTM

Repositório referente ao Trabalho de Conclusão de Curso (TCC) focado na classificação automática de sinais de eletrocardiograma (ECG) e identificação de arritmias cardíacas utilizando redes neurais recorrentes do tipo **LSTM (Long Short-Term Memory)**.

## Sobre o Projeto

O objetivo do estudo é avaliar o desempenho de redes LSTM na categorização de batimentos cardíacos da base **MIT-BIH Arrhythmia (ECG Heartbeat Categorization Dataset)**, investigando o impacto do forte desbalanceamento natural entre batimentos normais e diferentes tipos de arritmia.

Foram explorados dois cenários de classificação:
- **Cenário Binário:** Normal vs. Arritmia (2 classes).
- **Cenário Multiclasse:** Normal (`N`), Supraventricular (`S`), Ventricular (`V`), Fusão (`F`) e Desconhecido (`Q`) (5 classes).

Além disso, foram comparadas duas estratégias de tratamento de desbalanceamento:
- **v2 (Ponderação de Classes):** Treinamento na distribuição original utilizando pesos de classe suavizados ($\sqrt{w}$).
- **v3 (Reamostragem Balanceada):** Balanceamento da base de treino via subamostragem e aumento de dados com ruído gaussiano leve.

## Resultados Obtidos (Conjunto de Teste)

| Estratégia | Cenário | Acurácia | Precisão Macro | Recall Macro | F1-Score Macro |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v2 (Pesos de classe)** | Multiclasse (5 classes) | 83,82% | 53,47% | 60,01% | 54,49% |
| **v2 (Pesos de classe)** | Binário (Normal vs. Arritmia) | **97,05%** | **95,33%** | **94,24%** | **94,78%** |
| **v3 (Treino balanceado)** | Multiclasse (5 classes) | 83,13% | **55,23%** | **84,69%** | **61,03%** |
| **v3 (Treino balanceado)** | Binário (Normal vs. Arritmia) | 93,85% | 87,49% | 93,38% | 90,03% |

### Principais Conclusões
- **Cenário Multiclasse:** O balanceamento por reamostragem (**v3**) elevou o *Recall Macro* de **60,01% para 84,69%** e o *F1 Macro* de **54,49% para 61,03%**, reduzindo drasticamente falsos negativos nas classes raras de arritmia.
- **Cenário Binário:** O uso de pesos de classe suavizados (**v2**) apresentou desempenho superior em todas as métricas (**97,05% de acurácia** e **94,78% de F1 Macro**), com menor custo computacional.

## Estrutura do Repositório

- `ecg_lstm_completo.ipynb`: Notebook principal contendo pré-processamento, construção da arquitetura LSTM, treinamento (`v2` e `v3`), avaliação e geração de gráficos.
- `results/`: Pasta com as métricas consolidadas (`.csv`), históricos de treinamento (`.json`), curvas de aprendizado e matrizes de confusão (`.png`).

## Tecnologias Utilizadas

- **Python 3**
- **TensorFlow / Keras**
- **Scikit-learn**
- **NumPy & Pandas**
- **Matplotlib**
