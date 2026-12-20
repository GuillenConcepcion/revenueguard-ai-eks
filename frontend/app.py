"""Dashboard interactivo de Retención de Clientes (Streamlit).

Consume exclusivamente la API REST en FastAPI (cero acceso directo a PostgreSQL).
"""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Churn Intelligence Platform",
    page_icon="📉",
    layout="wide",
)


def api_get(path: str) -> dict | None:
    try:
        resp = requests.get(f"{API_BASE_URL}{path}", timeout=6)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        st.error(f"Error consultando `{API_BASE_URL}{path}`: {exc}")
        return None


def api_post(path: str, payload: dict) -> dict | None:
    try:
        resp = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=6)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        st.error(f"Error llamando `{API_BASE_URL}{path}`: {exc}")
        return None


def risk_color(tier: str) -> str:
    return {"High": "#d93025", "Medium": "#f29900", "Low": "#188038"}.get(tier, "#5f6368")


st.title("📉 Churn Intelligence Platform")
st.caption("Arquitectura 3 Capas en AWS EKS: PostgreSQL (RFM) → FastAPI (XGBoost / Baseline) → Streamlit (What-If)")

with st.sidebar:
    st.header("Estado del Servicio")
    st.code(API_BASE_URL, language=None)
    health = api_get("/health")
    if health and health.get("status") == "ok":
        st.success("API FastAPI: Online")
    else:
        st.warning("API FastAPI no disponible")
    st.markdown("---")
    st.markdown(
        "**Ciclo Digital Intelligence (IVADO):**\n"
        "- **Understand:** KPIs & RFM\n"
        "- **Predict:** Probabilidad calibrada\n"
        "- **Decide:** Simulador What-If en USD"
    )

tab_sim, tab_mc, tab_rfm, tab_gov = st.tabs(
    [
        "🎯 Simulador What-If (Cliente)",
        "🎲 Simulación Monte Carlo (Cartera)",
        "📊 Resumen RFM (Understand)",
        "🤖 Gobernanza del Modelo (Predict)",
    ]
)

# -----------------------------------------------------------------------------
# TAB 1: Simulador What-If (POST /predict)
# -----------------------------------------------------------------------------
with tab_sim:
    st.subheader("Simulador de Riesgo de Abandono e Intervención")
    st.write("Ajusta el perfil del cliente y aplica palancas de retención para evaluar en tiempo real el impacto en USD.")

    col_left, col_right = st.columns([1.05, 1.35], gap="large")

    with col_left:
        st.markdown("#### Perfil del Cliente (Escenario Base)")
        tenure = st.slider("Antigüedad (meses)", 1, 72, 6)
        contract = st.selectbox("Tipo de contrato", ["Month-to-Month", "One Year", "Two Year"], index=0)
        internet = st.selectbox("Servicio principal", ["Fiber Optic", "DSL", "None"], index=0)
        monthly = st.slider("Cargo mensual bruto (USD)", 18.0, 140.0, 88.0, step=1.0)
        tickets = st.slider("Tickets de soporte (últimos 90 días)", 0, 12, 3)
        recency = st.slider("Recency: días desde última interacción", 1, 120, 38)
        frequency = st.slider("Frequency: órdenes/uso (últimos 12m)", 1, 36, 5)
        autopay = st.toggle("Pago automático (Autopay) activo", value=False)

        st.markdown("#### Palancas de Retención (Escenario Simulado)")
        sim_discount = st.slider("Aplicar descuento (%)", 0, 35, 15, step=5)
        sim_contract = st.selectbox(
            "Ofrecer cambio de contrato",
            ["Mantener actual", "One Year", "Two Year"],
            index=1,
        )
        sim_autopay = st.toggle("Incentivar activación de Autopay", value=True, key="sim_autopay")

    base_payload = {
        "tenure_months": tenure,
        "contract_type": contract,
        "internet_service": internet,
        "monthly_charges": monthly,
        "discount_pct": 0.0,
        "support_tickets_90d": tickets,
        "recency_days": recency,
        "frequency_orders_12m": frequency,
        "autopay_enabled": autopay,
    }
    sim_payload = {
        **base_payload,
        "discount_pct": float(sim_discount),
        "contract_type": contract if sim_contract == "Mantener actual" else sim_contract,
        "autopay_enabled": autopay or sim_autopay,
    }

    base_pred = api_post("/predict", base_payload)
    sim_pred = api_post("/predict", sim_payload)

    with col_right:
        if base_pred and sim_pred:
            base_prob = base_pred["churn_probability"] * 100
            sim_prob = sim_pred["churn_probability"] * 100
            delta_pp = sim_prob - base_prob

            base_var = base_pred["estimated_annual_revenue_at_risk"]
            sim_var = sim_pred["estimated_annual_revenue_at_risk"]
            expected_saved = max(base_var - sim_var, 0.0)

            m1, m2, m3 = st.columns(3)
            m1.metric("Riesgo Base", f"{base_prob:.1f}%", delta=base_pred["risk_tier"])
            m2.metric(
                "Riesgo con Intervención",
                f"{sim_prob:.1f}%",
                delta=f"{delta_pp:+.1f} pp",
                delta_color="inverse",
            )
            m3.metric("Ingreso Anual Salvado (E[USD])", f"${expected_saved:,.2f}")

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=sim_prob,
                    delta={"reference": base_prob, "decreasing": {"color": "#188038"}, "increasing": {"color": "#d93025"}},
                    number={"suffix": "%"},
                    title={"text": f"Probabilidad de Fuga Simulada ({sim_pred['model_name']})"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": risk_color(sim_pred["risk_tier"])},
                        "steps": [
                            {"range": [0, 35], "color": "#e6f4ea"},
                            {"range": [35, 65], "color": "#fef7e0"},
                            {"range": [65, 100], "color": "#fce8e6"},
                        ],
                    },
                )
            )
            gauge.update_layout(height=280, margin=dict(l=20, r=20, t=55, b=10))
            st.plotly_chart(gauge, use_container_width=True)

            st.info(f"**Acción recomendada:** {sim_pred['recommended_action']}")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Factores clave de riesgo (Escenario Base)**")
                if base_pred["key_risk_drivers"]:
                    for d in base_pred["key_risk_drivers"]:
                        st.markdown(f"- {d}")
                else:
                    st.markdown("- Sin factores críticos activos.")
            with c2:
                st.markdown("**Impacto Financiero Anualizado**")
                compare_df = pd.DataFrame(
                    {
                        "Escenario": ["Base", "Con Intervención"],
                        "Ingreso en Riesgo (USD)": [base_var, sim_var],
                    }
                )
                fig_var = px.bar(
                    compare_df,
                    x="Escenario",
                    y="Ingreso en Riesgo (USD)",
                    color="Escenario",
                    color_discrete_map={"Base": "#d93025", "Con Intervención": "#188038"},
                    text_auto=".0f",
                )
                fig_var.update_layout(height=220, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_var, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 2: Simulación Probabilística Monte Carlo (POST /simulate)
# -----------------------------------------------------------------------------
with tab_mc:
    st.subheader("Simulación Probabilística Monte Carlo — ROI de Campaña de Retención")
    st.write(
        "Simula miles de escenarios estocásticos sobre toda la cartera en PostgreSQL (`customer_rfm_features`), "
        "incorporando incertidumbre en la **aceptación de la oferta (Beta)** y el **abandono individual (Bernoulli)**."
    )

    mc_left, mc_right = st.columns([1.0, 1.5], gap="large")

    with mc_left:
        st.markdown("#### Parámetros de la Campaña")
        mc_threshold = st.slider("Umbral de intervención τ — P(churn) ≥ τ", 0.20, 0.85, 0.45, step=0.05)
        mc_discount = st.slider("Descuento ofrecido (%)", 0.0, 35.0, 15.0, step=2.5)
        mc_accept = st.slider("Tasa media de aceptación esperada (%)", 10, 95, 55, step=5)
        mc_cost = st.slider("Costo operativo por contacto (USD)", 0.0, 100.0, 15.0, step=5.0)
        mc_upgrade = st.toggle("Ofrecer migración a contrato One Year", value=True)
        mc_autopay = st.toggle("Incentivar activación de Autopay", value=True, key="mc_autopay")
        mc_horizon = st.selectbox("Horizonte financiero (meses)", [6, 12, 24], index=1)
        mc_iters = st.select_slider("Iteraciones Monte Carlo", options=[500, 1000, 2000, 5000], value=2000)

    mc_payload = {
        "risk_threshold": mc_threshold,
        "discount_pct": mc_discount,
        "offer_acceptance_rate": mc_accept / 100.0,
        "contact_cost_usd": mc_cost,
        "upgrade_to_one_year": mc_upgrade,
        "enable_autopay": mc_autopay,
        "n_simulations": mc_iters,
        "horizon_months": mc_horizon,
        "seed": 42,
    }
    mc_res = api_post("/simulate", mc_payload)

    with mc_right:
        if mc_res:
            s = mc_res["summary"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Beneficio Neto E[USD]", f"${s['expected_net_benefit_usd']:,.0f}")
            k2.metric("P(ROI > 0)", f"{s['prob_positive_roi']:.1f}%")
            k3.metric("Clientes Intervenidos", f"{s['targeted_customers']:,} ({s['targeted_pct']:.1f}%)")
            k4.metric("Clientes Salvados (E)", f"{s['expected_customers_saved']:.1f}")

            st.caption(
                f"Intervalo de confianza 90% del Beneficio Neto: **P5 = ${s['p5_net_benefit_usd']:,.0f}** · "
                f"**Mediana = ${s['median_net_benefit_usd']:,.0f}** · "
                f"**P95 = ${s['p95_net_benefit_usd']:,.0f}** · "
                f"Costo operativo campaña: **${s['total_campaign_cost_usd']:,.0f}**"
            )

            hist = mc_res["histogram"]
            if hist["bin_centers"]:
                fig_hist = go.Figure(
                    data=[
                        go.Bar(
                            x=hist["bin_centers"],
                            y=hist["counts"],
                            marker_color=["#188038" if v > 0 else "#d93025" for v in hist["bin_centers"]],
                            name="Frecuencia",
                        )
                    ]
                )
                fig_hist.add_vline(x=0, line_dash="dash", line_color="#202124", annotation_text="Breakeven $0")
                fig_hist.add_vline(
                    x=s["p5_net_benefit_usd"],
                    line_dash="dot",
                    line_color="#d93025",
                    annotation_text="P5",
                    annotation_position="top left",
                )
                fig_hist.add_vline(
                    x=s["p95_net_benefit_usd"],
                    line_dash="dot",
                    line_color="#188038",
                    annotation_text="P95",
                    annotation_position="top right",
                )
                fig_hist.update_layout(
                    title=f"Distribución del Beneficio Neto ({mc_iters:,} simulaciones · {mc_horizon}m)",
                    xaxis_title="Beneficio Neto de la Estrategia (USD)",
                    yaxis_title="Frecuencia",
                    height=310,
                    margin=dict(l=20, r=20, t=45, b=20),
                )
                st.plotly_chart(fig_hist, use_container_width=True)

            curve = mc_res["threshold_curve"]
            if curve:
                curve_df = pd.DataFrame(curve)
                opt_tau = mc_res["optimal_threshold"]
                fig_tau = px.line(
                    curve_df,
                    x="threshold",
                    y="expected_net_benefit_usd",
                    markers=True,
                    title=f"Optimización del Umbral τ (óptimo matemático: τ* = {opt_tau:.2f})",
                    labels={
                        "threshold": "Umbral de riesgo τ",
                        "expected_net_benefit_usd": "Beneficio Neto Esperado (USD)",
                    },
                )
                fig_tau.add_vline(x=opt_tau, line_dash="dash", line_color="#188038", annotation_text=f"τ*={opt_tau:.2f}")
                fig_tau.add_vline(x=mc_threshold, line_dash="dot", line_color="#1a73e8", annotation_text=f"Actual={mc_threshold:.2f}")
                fig_tau.update_layout(height=270, margin=dict(l=20, r=20, t=45, b=20))
                st.plotly_chart(fig_tau, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 3: Resumen Ejecutivo & RFM (GET /customers/summary)
# -----------------------------------------------------------------------------
with tab_rfm:
    st.subheader("KPIs del Portafolio (Vista SQL `customer_rfm_features`)")
    summary = api_get("/customers/summary")
    if summary:
        ov = summary["overall"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Clientes", f"{int(ov['total_customers']):,}")
        k2.metric("Tasa de Fuga", f"{ov['churn_rate_pct']:.1f}%")
        k3.metric("MRR Total (Neto)", f"${ov['total_mrr']:,.0f}")
        k4.metric("MRR Promedio", f"${ov['avg_net_mrr']:,.2f}")

        r1, r2 = st.columns(2)
        with r1:
            df_contract = pd.DataFrame(summary["by_contract"])
            fig_c = px.bar(
                df_contract,
                x="contract_type",
                y="churn_rate_pct",
                color="contract_type",
                title="Tasa de Fuga (%) por Tipo de Contrato",
                labels={"contract_type": "Contrato", "churn_rate_pct": "Churn (%)"},
                text_auto=".1f",
            )
            fig_c.update_layout(showlegend=False)
            st.plotly_chart(fig_c, use_container_width=True)
        with r2:
            df_cohort = pd.DataFrame(summary["by_cohort"])
            fig_h = px.bar(
                df_cohort,
                x="tenure_cohort",
                y="churn_rate_pct",
                color="avg_monetary_score",
                title="Tasa de Fuga (%) por Cohorte de Antigüedad",
                labels={"tenure_cohort": "Cohorte", "churn_rate_pct": "Churn (%)", "avg_monetary_score": "Score M (RFM)"},
                text_auto=".1f",
            )
            st.plotly_chart(fig_h, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 3: Gobernanza del Modelo (GET /metrics)
# -----------------------------------------------------------------------------
with tab_gov:
    st.subheader("Evaluación de Algoritmos e Importancia de Variables")
    metrics_data = api_get("/metrics")
    if metrics_data:
        best = metrics_data["metrics"]
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Modelo Promovido", metrics_data["selected_model"])
        g2.metric("ROC-AUC (Holdout)", f"{best['roc_auc']:.4f}")
        g3.metric("PR-AUC (Holdout)", f"{best['pr_auc']:.4f}")
        g4.metric("Brier Score", f"{best['brier_score']:.4f}")

        st.markdown("#### Comparativa: Baseline vs. Ensambles")
        comp_df = pd.DataFrame(metrics_data["model_comparison"])[
            ["model", "roc_auc", "pr_auc", "f1", "brier_score"]
        ]
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        imp_df = pd.DataFrame(metrics_data["feature_importance"]).sort_values("importance", ascending=True)
        fig_imp = px.bar(
            imp_df,
            x="importance",
            y="feature",
            orientation="h",
            title="Importancia de Variables (Permutation Importance en Holdout — PR-AUC)",
            labels={"importance": "Impacto en PR-AUC", "feature": "Variable"},
        )
        st.plotly_chart(fig_imp, use_container_width=True)
