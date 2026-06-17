# app/dashboard_cmms.py
import csv
import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from datetime import datetime

# -------------------- CONFIGURAÇÃO DA PÁGINA --------------------
st.set_page_config(
    page_title="CBA - Monitoramento Preditivo",
    page_icon="🏭",
    layout="wide"
)

# -------------------- FUNÇÕES AUXILIARES --------------------


@st.cache_resource
def carregar_recursos():
    """Carrega modelo, scaler e dataset uma única vez."""
    modelo = joblib.load('models/modelo_falha.pkl')
    scaler = joblib.load('models/scaler_cmms.pkl')
    df = pd.read_csv('data/features_telemetry.csv')
    df['datetime'] = pd.to_datetime(df['datetime'])
    return modelo, scaler, df


def obter_features_atuais(df, machine_id):
    """Retorna array normalizado das features e o timestamp da última leitura da máquina."""
    df_maq = df[df['machineID'] == machine_id].copy()
    if df_maq.empty:
        return None, None, None
    ultima_linha = df_maq.iloc[-1]
    feature_cols = [col for col in df.columns if col not in [
        'machineID', 'datetime', 'target']]
    X = ultima_linha[feature_cols].values.reshape(1, -1)
    X_scaled = scaler.transform(X)
    return X_scaled, ultima_linha['datetime'], feature_cols


def prever_falha(X_scaled, modelo, threshold=0.3):
    """Retorna predição (0/1) e probabilidade de falha."""
    proba = modelo.predict_proba(X_scaled)[0, 1]
    pred = 1 if proba > threshold else 0
    return pred, proba


def obter_importancia_local(modelo, X_scaled, feature_cols):
    """Retorna as top 5 features mais importantes para esta predição."""
    if hasattr(modelo, 'feature_importances_'):
        importancias = modelo.feature_importances_
        # Importância local aproximada: multiplica valor da feature pela importância global
        indices = np.argsort(importancias * np.abs(X_scaled[0]))[::-1][:5]
        top_features = {feature_cols[i]: {
            'importancia': importancias[i],
            'valor': X_scaled[0][i]
        } for i in indices}
        return top_features
    return {}


def gerar_ordem_servico(machine_id, probabilidade, timestamp):
    """Cria uma nova OS e a persiste no arquivo CSV."""
    nova_os = {
        'id_os': f"OS-{datetime.now().strftime('%Y%m%d%H%M%S')}",
        'machineID': machine_id,
        'data_emissao': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'data_referencia': str(timestamp),
        'probabilidade_falha': f"{probabilidade:.2%}",
        'status': 'Aberta',
        'recomendacao': 'Inspecionar sensores de vibração e temperatura. Verificar histórico de falhas.'
    }
    arquivo_existe = os.path.exists('data/ordens_servico.csv')
    with open('data/ordens_servico.csv', 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=nova_os.keys())
        if not arquivo_existe:
            writer.writeheader()
        writer.writerow(nova_os)
    return nova_os['id_os']


def fechar_ordem_servico(id_os):
    """Atualiza o status de uma OS para 'Fechada'."""
    if not os.path.exists('data/ordens_servico.csv'):
        return False
    df_os = pd.read_csv('data/ordens_servico.csv')
    if id_os in df_os['id_os'].values:
        df_os.loc[df_os['id_os'] == id_os, 'status'] = 'Fechada'
        df_os.to_csv('data/ordens_servico.csv', index=False)
        return True
    return False


def carregar_historico_os():
    """Retorna DataFrame com as OS já geradas."""
    if not os.path.exists('data/ordens_servico.csv'):
        return pd.DataFrame()
    return pd.read_csv('data/ordens_servico.csv')


def calcular_ranking_risco(df, modelo, scaler, threshold=0.3):
    """Calcula a última probabilidade de falha para todas as máquinas."""
    maquinas = df['machineID'].unique()
    ranking = []
    feature_cols = [col for col in df.columns if col not in [
        'machineID', 'datetime', 'target']]
    for maq in maquinas:
        X_scaled, timestamp, _ = obter_features_atuais(df, maq)
        if X_scaled is not None:
            _, proba = prever_falha(X_scaled, modelo, threshold)
            ranking.append(
                {'machineID': maq, 'probabilidade': proba, 'ultima_leitura': timestamp})
    return pd.DataFrame(ranking).sort_values('probabilidade', ascending=False)


def exibir_indicador_sensor(valor_atual, media_historica, desvio_padrao, nome_sensor, unidade):
    """Exibe um indicador colorido baseado no desvio do valor normal."""
    if desvio_padrao == 0:
        delta = 0
    else:
        delta = (valor_atual - media_historica) / desvio_padrao

    if abs(delta) < 1.5:
        cor = "normal"
    elif abs(delta) < 3:
        cor = "orange"
    else:
        cor = "red"

    st.metric(
        label=f"{nome_sensor} ({unidade})",
        value=f"{valor_atual:.2f}",
        delta=f"{delta:+.1f} σ",
        delta_color=cor
    )


# -------------------- CARREGAR RECURSOS --------------------
modelo, scaler, df_telemetry = carregar_recursos()

# -------------------- TÍTULO --------------------
st.title("🏭 CBA - Sistema de Monitoramento Preditivo")
st.markdown("Painel de acompanhamento de ativos com previsão de falhas em 24h.")

# -------------------- SIDEBAR --------------------
st.sidebar.header("⚙️ Controles")
maquinas_disponiveis = sorted(df_telemetry['machineID'].unique())
maquina_selecionada = st.sidebar.selectbox(
    "Selecione a máquina:", maquinas_disponiveis)

# Threshold ajustável
threshold = st.sidebar.slider(
    "Limiar de alerta (threshold)",
    min_value=0.1, max_value=0.9, value=0.3, step=0.05,
    help="Probabilidade mínima para gerar alerta. Quanto menor, mais sensível."
)

# Janela de tendência
janela_tendencia = st.sidebar.selectbox(
    "Janela de tendência",
    options=[24, 48, 168],
    format_func=lambda x: f"{x} horas" if x <= 48 else "7 dias",
    index=1
)

df_maquina = df_telemetry[df_telemetry['machineID'] == maquina_selecionada]
ultimo_timestamp = df_maquina['datetime'].max()
st.sidebar.markdown(f"**Última leitura:** {ultimo_timestamp}")

# -------------------- ABA PRINCIPAL: VISÃO DA MÁQUINA --------------------
tab1, tab2 = st.tabs(["🔍 Diagnóstico Individual", "📊 Visão Consolidada"])

with tab1:
    st.subheader(f"📊 Sensores da Máquina {maquina_selecionada}")

    dados_atuais = df_maquina[df_maquina['datetime']
                              == ultimo_timestamp].iloc[-1]

    # Calcular médias históricas para referência
    medias_historicas = df_maquina[[
        'volt', 'rotate', 'pressure', 'vibration']].mean()
    desvios_historicos = df_maquina[[
        'volt', 'rotate', 'pressure', 'vibration']].std()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        exibir_indicador_sensor(
            dados_atuais['volt'], medias_historicas['volt'],
            desvios_historicos['volt'], "Voltagem", "V"
        )
    with col2:
        exibir_indicador_sensor(
            dados_atuais['rotate'], medias_historicas['rotate'],
            desvios_historicos['rotate'], "Rotação", "RPM"
        )
    with col3:
        exibir_indicador_sensor(
            dados_atuais['pressure'], medias_historicas['pressure'],
            desvios_historicos['pressure'], "Pressão", "psi"
        )
    with col4:
        exibir_indicador_sensor(
            dados_atuais['vibration'], medias_historicas['vibration'],
            desvios_historicos['vibration'], "Vibração", "mm/s"
        )

    # -------------------- PREDIÇÃO E ALERTA --------------------
    X_atual, timestamp_atual, feature_cols = obter_features_atuais(
        df_telemetry, maquina_selecionada)

    if X_atual is None:
        st.error("Máquina sem dados disponíveis.")
    else:
        predicao, probabilidade = prever_falha(X_atual, modelo, threshold)

        st.markdown("---")
        st.subheader("🔮 Previsão de Falha (próximas 24h)")
        col_diag1, col_diag2 = st.columns(2)
        with col_diag1:
            if predicao == 1:
                st.error(
                    f"⚠️ **ALERTA: Alta probabilidade de falha ({probabilidade:.1%})**")
            else:
                st.success(
                    f"✅ **Máquina operando normalmente ({probabilidade:.1%})**")
        with col_diag2:
            st.metric("Probabilidade de falha", f"{probabilidade:.1%}")

        # --- Interpretabilidade: Top Features ---
        st.markdown("---")
        st.subheader("🔍 Principais Features Influenciando a Predição")
        importancia = obter_importancia_local(modelo, X_atual, feature_cols)
        if importancia:
            df_importancia = pd.DataFrame([
                {
                    'Feature': nome_feature,
                    'Importância Global': f"{info['importancia']:.4f}",
                    'Valor Normalizado': f"{info['valor']:.2f}"
                }
                for nome_feature, info in importancia.items()
            ])
            st.dataframe(df_importancia, width='stretch',
                         hide_index=True)
            st.caption("""
            Estas são as features que mais contribuíram para a decisão do modelo. 
            Valores normalizados distantes de zero indicam comportamento anormal do sensor.
            """)
        else:
            st.info("Modelo não suporta extração de importância local.")

        # Botão de gerar OS
        if predicao == 1:
            st.markdown("---")
            st.subheader("📋 Gerar Ordem de Serviço")
            col_os1, col_os2 = st.columns(2)
            with col_os1:
                if st.button("Gerar OS no CMMS", type="primary"):
                    id_gerado = gerar_ordem_servico(
                        maquina_selecionada, probabilidade, timestamp_atual)
                    st.success(
                        f"Ordem de serviço **{id_gerado}** gerada com sucesso!")
                    st.rerun()
            with col_os2:
                if st.button("📧 Simular Envio de Alerta por E-mail"):
                    st.info(f"Alerta simulado enviado para manutencao@cba.com: "
                            f"Máquina {maquina_selecionada} com {probabilidade:.1%} de probabilidade de falha.")
                    st.success("Equipe de manutenção notificada (simulação).")

        # Gráfico de tendência
        st.markdown("---")
        st.subheader(f"📈 Tendência Recente ({janela_tendencia}h)")
        ultimas_horas = df_maquina[df_maquina['datetime'] >
                                   df_maquina['datetime'].max() - pd.Timedelta(hours=janela_tendencia)]
        if not ultimas_horas.empty:
            fig, axes = plt.subplots(2, 2, figsize=(12, 6))
            variaveis = ['vibration', 'rotate', 'pressure', 'volt']
            for ax, var in zip(axes.flat, variaveis):
                ax.plot(
                    ultimas_horas['datetime'], ultimas_horas[var], linewidth=0.8, color='steelblue')
                ax.axhline(y=medias_historicas[var], color='orange',
                           linestyle='--', alpha=0.5, label='Média histórica')
                ax.set_title(var.capitalize())
                ax.legend(fontsize='x-small')
                ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.info("Dados insuficientes para tendência.")

with tab2:
    st.subheader("📊 Ranking de Máquinas Críticas")
    st.caption("Atualizado com a última leitura disponível de cada máquina.")

    df_ranking = calcular_ranking_risco(
        df_telemetry, modelo, scaler, threshold)

    if not df_ranking.empty:
        # Aplicar estilo condicional
        def colorir_risco(val):
            if val > threshold:
                return 'background-color: #ffcccc'
            return ''

        st.dataframe(
            df_ranking.style.format({'probabilidade': '{:.2%}'})
            .map(colorir_risco, subset=['probabilidade'])
            .bar(subset=['probabilidade'], color='lightcoral'),
            width=True,
            height=400
        )
        st.metric(
            "Máquinas em estado crítico",
            value=len(df_ranking[df_ranking['probabilidade'] > threshold]),
            delta=f"Threshold: {threshold:.0%}"
        )
    else:
        st.info("Não foi possível calcular o ranking.")

# -------------------- HISTÓRICO DE ORDENS DE SERVIÇO --------------------
st.markdown("---")
st.subheader("📋 Histórico de Ordens de Serviço")
df_os = carregar_historico_os()
if not df_os.empty:
    col_hist1, col_hist2 = st.columns([3, 1])
    with col_hist1:
        st.dataframe(df_os, use_container_width=True)
    with col_hist2:
        st.subheader("Ações")
        os_abertas = df_os[df_os['status'] == 'Aberta']
        if not os_abertas.empty:
            os_selecionada = st.selectbox(
                "OS para fechar:", os_abertas['id_os'].tolist())
            if st.button("Fechar OS Selecionada"):
                if fechar_ordem_servico(os_selecionada):
                    st.success(f"OS {os_selecionada} fechada com sucesso!")
                    st.rerun()
                else:
                    st.error("Erro ao fechar OS.")
        else:
            st.info("Nenhuma OS aberta.")
else:
    st.info("Nenhuma ordem de serviço gerada ainda.")
