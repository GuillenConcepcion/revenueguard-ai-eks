"""Dashboard interactivo RevenueGuard AI (Streamlit — API-only, SHAP local + Monte Carlo)."""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="RevenueGuard AI — Telco Churn", page_icon="📉", layout="wide")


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
        resp = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        st.error(f"Error llamando `{API_BASE_URL}{path}`: {exc}")
        return None


def risk_color(tier: str) -> str:
    return {"High": "#d93025", "Medium": "#f29900", "Low": "#188038"}.get(tier, "#5f6368")


st.title("📉 RevenueGuard AI — Customer Retention Platform")
st.caption("IBM Telco Customer Churn (Kaggle · 7,043 clientes) · PostgreSQL RFM → FastAPI + SHAP → Streamlit → AWS EKS")

with st.sidebar:
    st.header("Estado del Servicio")
    st.code(API_BASE_URL, language=None)
    ready = api_get("/ready")
    if ready and ready.get("status") == "ready":
        st.success(f"API Online · SHAP: {'OK' if ready.get('shap_ready') else 'N/A'}")
    else:
        st.warning("API FastAPI no disponible")
    st.markdown("---")
    st.markdown(
        "**Digital Intelligence (IVADO):**\n"
        "- **Understand:** KPIs & RFM real\n"
        "- **Predict:** 5-Fold CV + SHAP + ECE\n"
        "- **Decide:** What-If & Monte Carlo USD"
    )

tab_sim, tab_mc, tab_rfm, tab_gov = st.tabs(
    [
        "🎯 What-If + SHAP Local",
        "🎲 Simulación Monte Carlo",
        "📊 Resumen RFM (Kaggle)",
        "🤖 Gobernanza (CV + ECE + SHAP)",
    ]
)

# -----------------------------------------------------------------------------
# TAB 1: Simulador What-If + Explicabilidad Local SHAP
# -----------------------------------------------------------------------------
with tab_sim:
    st.subheader("Simulador Individual + Explicabilidad Local SHAP")
    col_left, col_right = st.columns([1.05, 1.35], gap="large")

    with col_left:
        st.markdown("#### Perfil del Cliente (Escenario Base)")
        tenure = st.slider("Antigüedad (meses)", 1, 72, 6, key="sim_tenure")
        contract = st.selectbox("Tipo de contrato", ["Month-to-month", "One year", "Two year"], index=0, key="sim_contract")
        internet = st.selectbox("Servicio de Internet", ["Fiber optic", "DSL", "No"], index=0, key="sim_internet")
        payment = st.selectbox(
            "Método de pago",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            index=0,
            key="sim_payment",
        )
        monthly = st.slider("Cargo mensual (USD)", 18.0, 120.0, 88.0, step=1.0, key="sim_monthly")
        services_cnt = st.slider("Servicios contratados (0–8)", 0, 8, 3, key="sim_services")
        online_sec = st.toggle("Online Security activo", value=False, key="sim_sec")
        tech_sup = st.toggle("Tech Support activo", value=False, key="sim_tech")
        paperless = st.toggle("Facturación digital (Paperless)", value=True, key="sim_paperless")
        senior = st.toggle("Senior Citizen", value=False, key="sim_senior")

        st.markdown("#### Palancas de Retención (Escenario Simulado)")
        sim_discount = st.slider("Aplicar descuento (%)", 0, 35, 15, step=5, key="sim_disc")
        sim_contract = st.selectbox("Ofrecer contrato", ["Mantener actual", "One year", "Two year"], index=1, key="sim_new_c")
        sim_autopay = st.toggle("Incentivar Autopay (Bank transfer)", value=True, key="sim_autopay")
        sim_tech = st.toggle("Incluir Tech Support", value=True, key="sim_add_tech")

    base_payload = {
        "senior_citizen": senior,
        "partner": False,
        "dependents": False,
        "tenure_months": tenure,
        "contract_type": contract,
        "internet_service": internet,
        "payment_method": payment,
        "online_security": online_sec,
        "tech_support": tech_sup,
        "paperless_billing": paperless,
        "autopay_enabled": "automatic" in payment.lower(),
        "services_count": services_cnt,
        "monthly_charges": monthly,
        "discount_pct": 0.0,
    }
    sim_payload = {
        **base_payload,
        "discount_pct": float(sim_discount),
        "contract_type": contract if sim_contract == "Mantener actual" else sim_contract,
        "payment_method": "Bank transfer (automatic)" if sim_autopay else payment,
        "autopay_enabled": sim_autopay or ("automatic" in payment.lower()),
        "tech_support": tech_sup or sim_tech,
    }

    base_pred = api_post("/predict", base_payload)
    sim_pred = api_post("/predict", sim_payload)

    with col_right:
        if base_pred and sim_pred:
            b_p, s_p = base_pred["churn_probability"] * 100, sim_pred["churn_probability"] * 100
            saved_usd = max(base_pred["estimated_annual_revenue_at_risk"] - sim_pred["estimated_annual_revenue_at_risk"], 0.0)

            m1, m2, m3 = st.columns(3)
            m1.metric("Riesgo Base", f"{b_p:.1f}%", delta=base_pred["risk_tier"])
            m2.metric("Riesgo Simulado", f"{s_p:.1f}%", delta=f"{s_p - b_p:+.1f} pp", delta_color="inverse")
            m3.metric("Ingreso Anual Salvado (E[USD])", f"${saved_usd:,.2f}")

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=s_p,
                    delta={"reference": b_p, "decreasing": {"color": "#188038"}, "increasing": {"color": "#d93025"}},
                    number={"suffix": "%"},
                    title={"text": f"Probabilidad de Fuga ({sim_pred['model_name']})"},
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
            gauge.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(gauge, use_container_width=True)
            st.info(f"**Acción recomendada:** {sim_pred['recommended_action']}")

            # Explicabilidad local REAL con SHAP
            contribs = base_pred.get("shap_contributions", [])
            if contribs:
                shap_df = pd.DataFrame(contribs).sort_values("shap_value", ascending=True)
                fig_shap = px.bar(
                    shap_df,
                    x="shap_value",
                    y="feature",
                    orientation="h",
                    color="direction",
                    color_discrete_map={"aumenta_riesgo": "#d93025", "reduce_riesgo": "#188038"},
                    title="Explicabilidad Local SHAP (Escenario Base — Top Drivers Reales)",
                    labels={"shap_value": "Contribución SHAP (log-odds)", "feature": "Variable"},
                )
                fig_shap.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_shap, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 2: Simulación Probabilística Monte Carlo
# -----------------------------------------------------------------------------
with tab_mc:
    st.subheader("Simulación Probabilística Monte Carlo (7,043 clientes reales)")
    mc_left, mc_right = st.columns([1.0, 1.5], gap="large")

    with mc_left:
        st.markdown("#### Parámetros de la Campaña")
        mc_threshold = st.slider("Umbral de intervención τ — P(churn) ≥ τ", 0.20, 0.85, 0.45, step=0.05, key="mc_tau")
        mc_discount = st.slider("Descuento ofrecido (%)", 0.0, 35.0, 15.0, step=2.5, key="mc_disc")
        mc_accept = st.slider("Tasa media de aceptación (%)", 10, 95, 55, step=5, key="mc_acc")
        mc_cost = st.slider("Costo operativo por contacto (USD)", 0.0, 100.0, 15.0, step=5.0, key="mc_cost")
        mc_upgrade = st.toggle("Ofrecer contrato One year", value=True, key="mc_upgrade")
        mc_autopay = st.toggle("Incentivar activación de Autopay", value=True, key="mc_autopay")
        mc_tech = st.toggle("Incluir Tech Support", value=False, key="mc_tech")
        mc_horizon = st.selectbox("Horizonte financiero (meses)", [6, 12, 24], index=1, key="mc_horizon")
        mc_iters = st.select_slider("Iteraciones Monte Carlo", options=[500, 1000, 2000, 5000], value=2000, key="mc_iters")

    mc_res = api_post(
        "/simulate",
        {
            "risk_threshold": mc_threshold,
            "discount_pct": mc_discount,
            "offer_acceptance_rate": mc_accept / 100.0,
            "contact_cost_usd": mc_cost,
            "upgrade_to_one_year": mc_upgrade,
            "enable_autopay": mc_autopay,
            "add_tech_support": mc_tech,
            "n_simulations": mc_iters,
            "horizon_months": mc_horizon,
            "seed": 42,
        },
    )

    with mc_right:
        if mc_res:
            s = mc_res["summary"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Beneficio Neto E[USD]", f"${s['expected_net_benefit_usd']:,.0f}")
            k2.metric("P(ROI > 0)", f"{s['prob_positive_roi']:.1f}%")
            k3.metric("Intervenidos", f"{s['targeted_customers']:,} ({s['targeted_pct']:.1f}%)")
            k4.metric("Salvados (E)", f"{s['expected_customers_saved']:.1f}")
            st.caption(
                f"IC 90%: **P5=${s['p5_net_benefit_usd']:,.0f}** · **P50=${s['median_net_benefit_usd']:,.0f}** · "
                f"**P95=${s['p95_net_benefit_usd']:,.0f}** · Costo campaña: **${s['total_campaign_cost_usd']:,.0f}**"
            )
            hist = mc_res["histogram"]
            if hist["bin_centers"]:
                fig_h = go.Figure(
                    data=[
                        go.Bar(
                            x=hist["bin_centers"],
                            y=hist["counts"],
                            marker_color=["#188038" if v > 0 else "#d93025" for v in hist["bin_centers"]],
                        )
                    ]
                )
                fig_h.add_vline(x=0, line_dash="dash", line_color="#202124", annotation_text="$0")
                fig_h.update_layout(title=f"Distribución Beneficio Neto ({mc_iters:,} iters)", height=290, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_h, use_container_width=True)

            curve_df = pd.DataFrame(mc_res["threshold_curve"])
            opt_tau = mc_res["optimal_threshold"]
            fig_t = px.line(
                curve_df,
                x="threshold",
                y="expected_net_benefit_usd",
                markers=True,
                title=f"Optimización de Umbral (τ* = {opt_tau:.2f})",
                labels={"threshold": "Umbral τ", "expected_net_benefit_usd": "Beneficio Neto Esperado (USD)"},
            )
            fig_t.add_vline(x=opt_tau, line_dash="dash", line_color="#188038", annotation_text=f"τ*={opt_tau:.2f}")
            fig_t.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_t, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 3: Resumen RFM (IBM Telco Kaggle)
# -----------------------------------------------------------------------------
with tab_rfm:
    st.subheader("KPIs del Portafolio Real (IBM Telco Customer Churn — PostgreSQL)")
    summary = api_get("/customers/summary")
    if summary:
        ov = summary["overall"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Clientes", f"{int(ov['total_customers']):,}")
        k2.metric("Tasa de Fuga Real", f"{ov['churn_rate_pct']:.2f}%")
        k3.metric("MRR Total", f"${ov['total_mrr']:,.0f}")
        k4.metric("MRR Promedio", f"${ov['avg_net_mrr']:,.2f}")

        c1, c2 = st.columns(2)
        with c1:
            fig_c = px.bar(
                pd.DataFrame(summary["by_contract"]),
                x="contract_type",
                y="churn_rate_pct",
                color="contract_type",
                title="Churn Real (%) por Contrato",
                text_auto=".1f",
            )
            fig_c.update_layout(showlegend=False)
            st.plotly_chart(fig_c, use_container_width=True)
        with c2:
            fig_co = px.bar(
                pd.DataFrame(summary["by_cohort"]),
                x="tenure_cohort",
                y="churn_rate_pct",
                color="avg_monetary_score",
                title="Churn Real (%) por Cohorte de Antigüedad",
                text_auto=".1f",
            )
            st.plotly_chart(fig_co, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 4: Gobernanza del Modelo (5-Fold CV + ECE + SHAP Global)
# -----------------------------------------------------------------------------
with tab_gov:
    st.subheader("Gobernanza: 5-Fold Stratified CV, Tuning, Calibración (ECE) y SHAP Global")
    metrics_data = api_get("/metrics")
    if metrics_data:
        best = metrics_data["metrics"]
        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric("Promovido", metrics_data["selected_model"])
        g2.metric("CV PR-AUC", f"{best['cv_pr_auc_mean']:.4f} ± {best['cv_pr_auc_std']:.4f}")
        g3.metric("Holdout ROC-AUC", f"{best['roc_auc']:.4f}")
        g4.metric("Brier Score", f"{best['brier_score']:.4f}")
        g5.metric("ECE (Calibración)", f"{best['ece']:.4f}")

        comp_df = pd.DataFrame(metrics_data["model_comparison"])[
            ["model", "cv_pr_auc_mean", "cv_pr_auc_std", "roc_auc", "pr_auc", "f1", "brier_score", "ece"]
        ]
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        l1, l2 = st.columns(2)
        with l1:
            imp_df = pd.DataFrame(metrics_data["feature_importance"]).sort_values("importance", ascending=True)
            fig_imp = px.bar(imp_df, x="importance", y="feature", orientation="h", title="SHAP Global (mean |SHAP|)")
            st.plotly_chart(fig_imp, use_container_width=True)
        with l2:
            rel_df = pd.DataFrame(best["reliability_curve"])
            fig_rel = go.Figure()
            fig_rel.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#64748b"), name="Ideal"))
            fig_rel.add_trace(
                go.Scatter(x=rel_df["mean_predicted_prob"], y=rel_df["observed_churn_rate"], mode="lines+markers", name="Modelo")
            )
            fig_rel.update_layout(
                title=f"Curva de Calibración (ECE = {best['ece']:.4f})",
                xaxis_title="Probabilidad predicha media",
                yaxis_title="Tasa real observada de churn",
            )
            st.plotly_chart(fig_rel, use_container_width=True)
