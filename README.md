# Classificação de Batimentos Cardíacos (ECG) e Detecção de Arritmias com LSTM

Repositório referente ao Trabalho de Conclusão de Curso (TCC) sobre a classificação automática de batimentos cardíacos e detecção de arritmias em sinais de eletrocardiograma (ECG) utilizando redes neurais recorrentes do tipo **LSTM (*Long Short-Term Memory*)** na base **MIT-BIH Arrhythmia**.

---

## Sobre o Projeto

O objetivo deste estudo é avaliar o desempenho de uma arquitetura LSTM de duas camadas na categorização de batimentos cardíacos do *ECG Heartbeat Categorization Dataset* (derivado do banco MIT-BIH), investigando o impacto do forte desbalanceamento entre batimentos normais (82,77%) e classes minoritárias de arritmia.

Foram explorados dois cenários de classificação:
- **Cenário 1 (Multiclasse):** Classificação em cinco categorias do padrão AAMI: Normal (`N`), Supraventricular (`S`), Ventricular (`V`), Fusão (`F`) e Desconhecido (`Q`).
- **Cenário 2 (Binário):** Detecção entre `Normal` (classe `N`) e `Arritmia` (agrupamento das classes `S`, `V`, `F` e `Q`).

Para tratar o desbalanceamento das classes, o estudo foi organizado em **três versões do experimento**:
- **v1 (Pesos Balanceados):** Ponderação inversa à frequência das classes ($w_c = N / (K \cdot n_c)$), sem corte de gradiente.
- **v2 (Pesos Suavizados):** Ponderação suavizada por raiz quadrada ($w'_c = \sqrt{w_c}$), corte de gradiente (norma 1,0) e taxa de aprendizado inicial de $5 \times 10^{-4}$.
- **v3 (Reamostragem Balanceada):** Treino sem pesos de classe, balanceado via *undersampling* da classe majoritária e *oversampling* com ruído gaussiano aplicado por máscara apenas à região ativa do sinal (preservando o trecho final de zeros do *padding*).

---

## Arquitetura do Modelo e Configurações

O modelo consiste em duas camadas **LSTM empilhadas** (64 e 32 unidades), cada uma seguida de **Dropout (0,3)**, uma camada densa de **32 neurônios (ReLU)** e camada de saída **Softmax** (5 neurônios no multiclasse e 2 no binário), totalizando 30.533 parâmetros no cenário multiclasse e 30.434 no binário.

### Configurações por Versão

| Parâmetro | v1 | v2 | v3 |
| :--- | :---: | :---: | :---: |
| **Pesos de classe** | Balanceados | Suavizados ($\sqrt{w}$) | Nenhum |
| **Reamostragem do treino** | Não | Não | Sim (20k/classe multi; 50k/classe bin.) |
| **Corte de gradiente (norma)** | Não | 1,0 | 1,0 |
| **Taxa de aprendizado inicial** | Padrão Adam ($10^{-3}$) | $5 \times 10^{-4}$ | $5 \times 10^{-4}$ |
| **Tamanho de lote (*batch size*)** | 256 | 256 | 256 |
| **Semente aleatória (*seed*)** | 42 | 42 | 42 |
| **Paciência (*EarlyStopping*)** | — | 8 (inicial) / 15 (final) | 15 |
| **Épocas executadas (multi. / bin.)** | 11 / 30 | 50 / 50 | 50 / 48 |

---

## Resultados Obtidos (Conjunto de Teste)

| Versão | Cenário | Acurácia | Precisão Macro | Recall Macro | F1-Score Macro |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v1 (Pesos balanceados)** | Multiclasse | 44,84% | 30,88% | 57,60% | 29,05% |
| **v2 (Pesos suavizados - final)** | Multiclasse | 83,82% | 53,47% | 60,01% | 54,49% |
| **v3 (Treino balanceado)** | Multiclasse | 83,13% | **55,23%** | **84,69%** | **61,03%** |
| **v1 (Pesos balanceados)** | Binário | 93,44% | 87,62% | 90,38% | 88,91% |
| **v2 (Pesos suavizados - final)** | Binário | **97,05%** | **95,33%** | **94,24%** | **94,78%** |
| **v3 (Treino balanceado)** | Binário | 93,85% | 87,49% | 93,38% | 90,03% |

### Principais Conclusões
- **Estabilização do treinamento:** A suavização dos pesos e o corte de gradiente (`v2`) eliminaram a divergência observada na `v1` no cenário multiclasse.
- **Compromisso entre sensibilidade e precisão:** No cenário multiclasse, a reamostragem (`v3`) elevou o *Recall Macro* de **60,01% para 84,69%**, aumentando a detecção das classes raras Supraventricular (`S`) e Fusão (`F`). No cenário binário, a `v2` alcançou o melhor equilíbrio geral (**97,05% de acurácia** e **94,78% de F1 Macro**), enquanto a `v3` atingiu o maior *recall* de arritmia (**92,66%**).

---

## Instruções para Execução

### 1. Obtenção do Conjunto de Dados
1. Acesse o [*ECG Heartbeat Categorization Dataset* no Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat).
2. Baixe e extraia os arquivos `mitbih_train.csv` e `mitbih_test.csv` para o diretório raiz do projeto (ou faça o upload no ambiente do Google Colab).

### 2. Instalação das Dependências
Caso execute localmente, recomenda-se Python 3.9+ e a instalação dos pacotes necessários (também listados em `requirements.txt`):

```bash
pip install tensorflow numpy pandas scikit-learn matplotlib
```

### 3. Execução dos Experimentos
1. Abra o notebook `ecg_lstm_completo.ipynb` no **Google Colab** (preferencialmente com aceleração por GPU ativa) ou em ambiente **Jupyter Notebook**.
2. Ajuste o caminho dos arquivos `mitbih_train.csv` e `mitbih_test.csv` na primeira célula de carregamento de dados, se necessário.
3. Execute as células sequencialmente para realizar o pré-processamento, treinar os modelos (`v1`, `v2` e `v3` nos cenários binário e multiclasse) e gerar as métricas e gráficos na pasta `results/`.

---

## Estrutura do Repositório

- `ecg_lstm_completo.ipynb`: Código-fonte completo com pré-processamento, definição da arquitetura LSTM, treinamento das versões (`v1`, `v2` e `v3`), avaliação no conjunto de teste e geração dos gráficos.
- `results/`: Registros dos experimentos realizados, contendo:
  - Tabelas de métricas por classe e métricas globais (`.csv`);
  - Históricos de perda e acurácia por época (`.json`);
  - Curvas de aprendizado e matrizes de confusão normalizadas (`.png`).
- `README.md`: Documentação geral do projeto, configurações, resultados e guia de reprodução.

---

## Tecnologias Utilizadas

- **Python 3**
- **TensorFlow / Keras**
- **Scikit-learn**
- **NumPy & Pandas**
- **Matplotlib**
