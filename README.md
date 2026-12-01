# healthcare-noshow-prediction
Pipeline de Machine Learning para prever faltas em consultas médicas (110 mil+ registros). Desenvolvido com Python, Scikit-learn (TargetEncoder, StratifiedKFold) e LightGBM, alcançando 81% de recall na detecção de absenteísmo para apoiar ações preventivas na saúde pública.

# Predição de Absenteísmo em Consultas Médicas (No-Show)
[![Run on Kaggle](https://img.shields.io/badge/Kaggle-Run%20Notebook-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/vitorifantunes/healthcare-noshow-prediction-vfa)

Modelo de classificação supervisionada para prever a probabilidade de não comparecimento de pacientes a consultas na rede pública de saúde, apoiando ações preventivas de confirmação ativa e otimização de agendas.

## Contexto de Negócio
O absenteísmo (*no-show*) gera ociosidade médica, aumento nas filas de espera e desperdício de recursos públicos. A partir de **110.527 registros** de agendamentos em Vitória (ES), este projeto identifica padrões comportamentais e operacionais para priorizar lembretes ativos e reagendamentos sem penalizar grupos vulneráveis.

## Principais Achados (EDA)
* **Desbalanceamento:** 79,8% dos pacientes compareceram e 20,2% faltaram.
* **Tempo de Espera (`WaitDays`):** Principal fator preditivo (>70% da importância do modelo). Consultas marcadas para o mesmo dia têm apenas **4,65%** de falta, enquanto esperas acima de 7 dias elevam o risco para **>32%**.
* **Engenharia de Atributos:** Discretização clínica de idade (`life_stage`), extração do dia da semana e codificação via `TargetEncoder` na variável de alta cardinalidade `Neighbourhood` (81 bairros) dentro de um `Pipeline` com `StratifiedKFold` para prevenir *data leakage*.

## Resultados e Modelo Campeão
Foram comparados três algoritmos baseados em árvores (`Decision Tree`, `Random Forest` e `LightGBM`) utilizando `class_weight='balanced'` para lidar com o desbalanceamento:

| Modelo | CV F1-Macro | Test Recall (Macro) | Test F1-Macro |
| :--- | :---: | :---: | :---: |
| **LightGBM (Campeão)** | **0.56** | **0.67** | **0.56** |
| Random Forest | 0.55 | 0.66 | 0.55 |
| Decision Tree | 0.54 | 0.65 | 0.54 |

* **Destaque Operacional:** O **LightGBM** alcançou **81% de Recall** na classe minoritária (capturando 3.615 de 4.464 faltas no conjunto de teste), priorizando a sensibilidade necessária para campanhas preventivas de contato (SMS/WhatsApp).

## Tecnologias Utilizadas
* **Linguagem:** Python
* **Manipulação & EDA:** Pandas, NumPy, Matplotlib, Seaborn
* **Modelagem & Validação:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `TargetEncoder`, `StratifiedKFold`), LightGBM

## Como Executar
1. Clone o repositório e instale as dependências: `pip install -r requirements.txt`
2. Baixe o dataset [Medical Appointment No Shows no Kaggle](https://www.kaggle.com/datasets/joniarroba/noshowappointments) e coloque o arquivo `KaggleV2-May-2016.csv` na raiz do projeto.
3. Execute o notebook em `notebooks/noshow_classification_analysis.ipynb`.
