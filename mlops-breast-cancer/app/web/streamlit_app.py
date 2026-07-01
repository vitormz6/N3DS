"""Aplicacao web em Streamlit para consumo da API de inferencia."""

from __future__ import annotations

import json
import os
from urllib import error, request

import streamlit as st
from sklearn.datasets import load_breast_cancer

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
BASE_FEATURE_TRANSLATIONS = {
    "radius": "raio",
    "texture": "textura",
    "perimeter": "perimetro",
    "area": "area",
    "smoothness": "suavidade",
    "compactness": "compacidade",
    "concavity": "concavidade",
    "concave points": "pontos concavos",
    "symmetry": "simetria",
    "fractal dimension": "dimensao fractal",
}


def call_health_endpoint() -> dict[str, str]:
    """Consulta endpoint de health da API."""
    try:
        with request.urlopen(f"{API_URL}/health", timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))
    except error.URLError:
        return {
            "status": "offline",
            "model_loaded": False,
            "model_name": "N/A",
            "version": "N/A",
        }


def call_predict_endpoint(features: list[float]) -> dict[str, str | float]:
    """Envia features para predicao."""
    payload = json.dumps({"features": features}).encode("utf-8")
    req = request.Request(
        f"{API_URL}/predict",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def build_feature_label(feature_name: str, idx: int) -> tuple[str, str]:
    """Monta rotulo legivel e texto de ajuda para cada feature."""
    if feature_name.startswith("mean "):
        base_name = feature_name.replace("mean ", "", 1)
        group_name = "Media"
    elif feature_name.startswith("worst "):
        base_name = feature_name.replace("worst ", "", 1)
        group_name = "Pior caso"
    elif feature_name.endswith(" error"):
        base_name = feature_name.replace(" error", "", 1)
        group_name = "Erro padrao"
    else:
        base_name = feature_name
        group_name = "Feature"

    base_label = BASE_FEATURE_TRANSLATIONS.get(base_name, base_name)
    label = f"{idx + 1:02d}. {group_name} de {base_label}"
    help_text = (
        f"Feature original: {feature_name}. "
        "Informe um valor numerico continuo do exame."
    )
    return label, help_text


def main() -> None:
    """Renderiza a interface principal."""
    st.set_page_config(page_title="MLOps Breast Cancer", page_icon=":brain:", layout="wide")
    st.title("MLOps Breast Cancer - Predicao")
    st.write(
        "Aplicacao de inferencia conectada a API FastAPI para classificacao "
        "de tumores como benigno ou maligno."
    )

    health = call_health_endpoint()
    st.subheader("Status da API e do Modelo")
    st.json(health)

    dataset = load_breast_cancer()
    defaults = dataset.data.mean(axis=0)
    feature_names = dataset.feature_names.tolist()

    st.subheader("Insira as 30 features")
    st.info(
        "Preencha os campos com os valores do exame. "
        "Eles estao organizados em 3 grupos: Medias, Erro padrao e Pior caso."
    )
    with st.expander("Como preencher cada campo"):
        st.markdown(
            "- **Medias**: medidas medias de cada atributo.\n"
            "- **Erro padrao**: variabilidade da medicao.\n"
            "- **Pior caso**: maiores valores observados para o atributo.\n"
            "- Se nao tiver os valores reais, use os padroes sugeridos."
        )

    feature_values: list[float] = [0.0] * len(feature_names)
    mean_tab, error_tab, worst_tab = st.tabs(
        ["Medias (1-10)", "Erro padrao (11-20)", "Pior caso (21-30)"]
    )
    tab_ranges = [
        (mean_tab, range(0, 10)),
        (error_tab, range(10, 20)),
        (worst_tab, range(20, 30)),
    ]

    for tab, indices in tab_ranges:
        with tab:
            cols = st.columns(2)
            for position, idx in enumerate(indices):
                column = cols[position % 2]
                feature_name = feature_names[idx]
                label, help_text = build_feature_label(feature_name, idx)
                with column:
                    value = st.number_input(
                        label=label,
                        value=float(defaults[idx]),
                        format="%.6f",
                        key=f"feature_{idx}",
                        help=help_text,
                    )
                    feature_values[idx] = float(value)

    if st.button("Realizar Predicao", type="primary"):
        try:
            result = call_predict_endpoint(feature_values)
            st.success("Predicao realizada com sucesso.")
            st.write(f"**Resultado:** {result['predicted_class']}")
            st.write(f"**Probabilidade:** {float(result['probability']):.4f}")
            st.write(f"**Modelo utilizado:** {result['model_used']}")
            st.write(f"**Versao:** {result['model_version']}")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8")
            st.error(f"Erro da API: {detail}")
        except error.URLError:
            st.error("Nao foi possivel conectar a API. Verifique se ela esta em execucao.")


if __name__ == "__main__":
    main()
