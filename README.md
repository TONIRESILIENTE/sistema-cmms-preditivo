# 🏭 Manutenção Preditiva com Machine Learning — CMMS Inteligente

> Projeto de portfólio que demonstra a aplicação de Machine Learning em manutenção industrial,  
> combinando conhecimento técnico de campo com ciência de dados para **prever falhas antes que aconteçam**.

---

## 📌 Visão Geral

Este projeto implementa um sistema de **manutenção preditiva baseado em telemetria de sensores** industriais. A partir de leituras contínuas de voltagem, rotação, pressão e vibração, um modelo XGBoost é capaz de identificar padrões precursores de falha, antecipando eventos com até 24 horas de antecedência.

O pipeline completo inclui:
- **Engenharia de features** a partir de dados brutos de sensores
- **Modelo XGBoost** treinado e otimizado para cenário de classes desbalanceadas
- **Dashboard Streamlit** interativo simulando um sistema CMMS (Computerized Maintenance Management System)
- **Geração automática de Ordens de Serviço (OS)** com base nas previsões

---

## 💡 Motivação

A manutenção reativa — intervir somente após a falha — gera custos elevados, paradas não planejadas e riscos operacionais. Combinando experiência prática com motores elétricos e sistemas industriais com técnicas modernas de Machine Learning, este projeto demonstra como **dados de sensores podem substituir a intuição por predição quantitativa**.

---

## 🗂️ Estrutura do Projeto

```
projeto_cmms/
├── app/
│   └── dashboard_cmms.py          # Dashboard Streamlit (CMMS simulado)
├── models/
│   ├── modelo_falha.pkl           # Modelo XGBoost treinado
│   └── scaler_cmms.pkl            # StandardScaler serializado
├── data/
│   └── features_telemetry.csv     # Dataset com features de telemetria
├── features_telemetry_sample.csv  # Amostra dos dados (1.000 registros)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔬 Dataset e Features

**Origem:** [Azure AI Gallery — Predictive Maintenance Dataset](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance)  
O dataset contém leituras horárias de sensores de **100 máquinas** ao longo de um ano.

### Sensores Brutos
| Feature | Descrição |
|---|---|
| `volt` | Voltagem (V) |
| `rotate` | Rotação (RPM) |
| `pressure` | Pressão (psi) |
| `vibration` | Vibração (mm/s) |

### Features Derivadas (Engenharia de Features)
Para cada sensor, foram calculadas 3 métricas em janelas temporais:

| Sufixo | Tipo | Descrição |
|---|---|---|
| `_mean` | Média móvel | Tendência central — indicador de deriva operacional |
| `_std` | Desvio padrão | Variabilidade — indicador de instabilidade |
| `_trend` | Tendência linear | Direção de mudança — indicador de degradação progressiva |

> **Nota técnica:** As features de média (`_mean`) dominam as importâncias do modelo (até 26,8% para `pressure_mean`), confirmando que é o **comportamento acumulado** — e não o pico isolado — que sinaliza falha iminente. Isso está alinhado com a observação prática de campo.

### Target
`target = 1` indica falha registrada nas próximas 24 horas.  
**Desbalanceamento:** ~2,4% de eventos positivos — tratado via `scale_pos_weight` no XGBoost.

---

## 🤖 Modelo

**Algoritmo:** XGBoost Classifier (`binary:logistic`)

| Parâmetro | Valor | Justificativa |
|---|---|---|
| `scale_pos_weight` | ~49.6 | Compensação de desbalanceamento (ratio negativo/positivo) |
| `eval_metric` | logloss | Métrica de treinamento adequada para probabilidades |
| `random_state` | 42 | Reprodutibilidade |
| `n_jobs` | -1 | Uso de todos os núcleos disponíveis |

**Threshold de decisão:** 0.3 (padrão = 0.5)  
→ Threshold reduzido para **aumentar o recall** — em manutenção, é preferível inspecionar uma máquina saudável a ignorar uma que vai falhar.

### Feature Importances (Ganho)

```
pressure_mean   ████████████████████ 26.8%
vibration_mean  ████████████████████ 24.9%
rotate_mean     ███████████████ 19.1%
volt_mean       ██████████████ 18.0%
vibration_std   █ 1.2%
... demais features < 1.2% cada
```

---

## 🖥️ Dashboard — CMMS Preditivo

Interface Streamlit com as seguintes funcionalidades:

- **Seleção de máquina** via sidebar
- **Cards de sensores** com leituras em tempo real (última telemetria)
- **Previsão de falha** com probabilidade e alerta visual (verde/vermelho)
- **Geração de OS** automática ao identificar risco elevado
- **Gráfico de tendência** das últimas 48 horas para os 4 sensores
- **Histórico de Ordens de Serviço** geradas

### Executar localmente

```bash
# 1. Clone o repositório
git clone https://github.com/TONIRESILIENTE/projeto_cmms.git
cd projeto_cmms

# 2. Crie e ative o ambiente virtual
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Execute o dashboard
streamlit run app/dashboard_cmms.py
```

---

## 📈 Contexto de Aplicação Real

| Cenário | Manutenção Reativa | Este Sistema |
|---|---|---|
| Tempo de resposta | Após a falha | Até 24h antes |
| Custo de parada | Não planejado | Programado |
| Peças de reposição | Urgência (frete expresso) | Antecipado |
| Impacto na produção | Alto | Minimizado |

---

## 🛠️ Stack Tecnológico

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)
![Pandas](https://img.shields.io/badge/Pandas-Data-green?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-Preprocessing-yellow)

---

## 👤 Sobre o Autor

**Toni** — Profissional de manutenção industrial em transição para Dados e IA.  
Combino experiência prática com motores elétricos e sistemas industriais com projetos de portfólio em Machine Learning aplicado à área de manutenção.

[![GitHub](https://img.shields.io/badge/GitHub-TONIRESILIENTE-black?logo=github)](https://github.com/TONIRESILIENTE)