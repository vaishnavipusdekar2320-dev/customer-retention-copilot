"""Customer Retention & Revenue Copilot — Single-file Streamlit Application."""

from __future__ import annotations

import io
import os
import sqlite3
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Page configuration & Light/Dark-friendly executive styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Retention & Revenue Copilot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "primary": "#4F46E5",     # Indigo
    "teal": "#0D9488",        # Retained / Low risk
    "amber": "#D97706",       # Medium risk / Warning
    "rose": "#E11D48",        # Churn / High risk
    "slate": "#64748B",       # Neutral
    "sky": "#0284C7",         # Accent blue
    "muted_grid": "rgba(128, 128, 128, 0.20)",
}

st.markdown(
    """
    <style>
    /* Clean executive layout spacing */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }

    /* Hero header card — adapts cleanly to Light & Dark themes */
    .hero-banner {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background: linear-gradient(
            135deg,
            rgba(79, 70, 229, 0.10) 0%,
            rgba(13, 148, 136, 0.08) 100%
        );
        margin-bottom: 1.1rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 0.25rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.94rem;
        opacity: 0.80;
        margin: 0;
    }

    /* KPI cards using Streamlit theme variables */
    .kpi-card {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-top: 3px solid var(--accent-color, #4F46E5);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.72;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.15;
        margin-bottom: 0.25rem;
    }
    .kpi-delta {
        font-size: 0.80rem;
        opacity: 0.78;
    }

    /* Risk & mode badges */
    .badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        color: #FFFFFF;
    }
    .badge-low { background-color: #0D9488; }
    .badge-medium { background-color: #D97706; }
    .badge-high { background-color: #E11D48; }
    .badge-indigo { background-color: #4F46E5; }
    .badge-slate { background-color: #475569; }

    /* Policy snippet & architecture cards */
    .info-card {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .info-card-title {
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 0.25rem;
    }
    .info-card-body {
        font-size: 0.86rem;
        opacity: 0.86;
        line-height: 1.48;
    }

    /* Crisp tab strip */
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Constants & Feature Schema
# ---------------------------------------------------------------------------
CONTRACT_OPTIONS = ["Month-to-month", "One year", "Two year"]
PLAN_OPTIONS = ["Starter", "Growth", "Pro", "Enterprise"]
PAYMENT_OPTIONS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (auto)",
    "Credit card (auto)",
]
YES_NO_OPTIONS = ["Yes", "No"]
TENURE_ORDER = ["0–6 mo", "7–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"]

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "support_tickets"]
CATEGORICAL_FEATURES = [
    "contract_type",
    "payment_method",
    "tech_support",
    "online_security",
    "plan_tier",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CORE_CSV_REQUIRED = [
    "tenure_months",
    "monthly_charges",
    "contract_type",
    "support_tickets",
    "payment_method",
    "tech_support",
]


# ---------------------------------------------------------------------------
# Built-in Company Retention Policy Knowledge Base (for TF-IDF RAG)
# ---------------------------------------------------------------------------
POLICY_DOCUMENTS: list[dict[str, Any]] = [
    {
        "doc_id": "POL-DISC-01",
        "title": "Tiered Discount & Contract Conversion Policy",
        "summary": "Approved loyalty discounts, annual contract incentives, and escalation caps.",
        "clauses": [
            {
                "clause_id": "POL-DISC-01.1",
                "heading": "Month-to-Month to Annual Conversion Incentive",
                "keywords": "month-to-month annual contract conversion discount lock-in switch",
                "text": (
                    "Customers on Month-to-month agreements with churn probability >= 50% "
                    "qualify for a 15% discount on their first 12 months when migrating to "
                    "a One year contract, or a 20% discount when migrating to a Two year contract. "
                    "Self-serve retention reps may approve up to 15% immediately."
                ),
            },
            {
                "clause_id": "POL-DISC-01.2",
                "heading": "High-Value CLV Retention Cap",
                "keywords": "high value clv enterprise pro discount approval manager monthly charges price",
                "text": (
                    "Accounts with estimated CLV >= $2,500 and High churn risk (>= 60%) qualify "
                    "for an enhanced loyalty credit of up to 20% for 6 months (Manager approval) "
                    "or up to 25% for 6 months (VP approval). Discounts may not be stacked with "
                    "promotional onboarding coupons and carry a 12-month cooldown."
                ),
            },
            {
                "clause_id": "POL-DISC-01.3",
                "heading": "Price-Sensitivity Plan Right-Sizing",
                "keywords": "monthly charges expensive budget starter growth downgrade price right-size",
                "text": (
                    "When monthly charges exceed plan-tier median by more than 15% and risk is "
                    "Medium or High, offer a complimentary plan-tier optimization review rather "
                    "than an indefinite discount. Allow one penalty-free tier step-down with "
                    "retained historical data."
                ),
            },
            {
                "clause_id": "POL-DISC-01.4",
                "heading": "Tenure Milestone Loyalty Credit",
                "keywords": "tenure loyal veteran 24 months renewal goodwill credit",
                "text": (
                    "Customers with 24+ months of tenure who signal cancellation risk receive "
                    "a one-time $25–$50 goodwill loyalty credit applied to the next invoice, "
                    "paired with a rate-lock guarantee for 12 months."
                ),
            },
        ],
    },
    {
        "doc_id": "POL-BILL-02",
        "title": "Billing Dispute & Refund SLA",
        "summary": "Rules for payment friction, electronic check failures, autopay credits, and refunds.",
        "clauses": [
            {
                "clause_id": "POL-BILL-02.1",
                "heading": "Electronic Check & Manual Payment Migration Credit",
                "keywords": "electronic check mailed check payment method autopay credit card bank transfer",
                "text": (
                    "Accounts paying by Electronic check or Mailed check show elevated involuntary "
                    "and friction-driven churn. Reps may offer a one-time $15 statement credit "
                    "when the customer switches to Credit card (auto) or Bank transfer (auto), "
                    "plus waive one recent late payment fee (up to $20)."
                ),
            },
            {
                "clause_id": "POL-BILL-02.2",
                "heading": "Disputed Charge & Pro-Rated Refund SLA",
                "keywords": "billing dispute refund sla invoice overcharge late fee error",
                "text": (
                    "All billing disputes must receive an initial acknowledgment within 4 business "
                    "hours and full resolution within 24 hours. Verified duplicate or erroneous "
                    "charges are refunded in full within 3–5 business days; service downtime "
                    "exceeding SLA qualifies for a pro-rated invoice credit."
                ),
            },
            {
                "clause_id": "POL-BILL-02.3",
                "heading": "Flexible Billing Pause & Grace Window",
                "keywords": "pause grace period short-term cash flow month-to-month cancellation",
                "text": (
                    "For customers citing temporary budget pressure, offer a 30-day billing grace "
                    "period or a 1-to-2 month account pause preserving configurations and history, "
                    "preventing full churn during short-term usage dips."
                ),
            },
        ],
    },
    {
        "doc_id": "POL-SUPP-03",
        "title": "Priority Support Upgrade Rules",
        "summary": "Service recovery, complimentary tech support trials, onboarding, and escalation SLAs.",
        "clauses": [
            {
                "clause_id": "POL-SUPP-03.1",
                "heading": "High Ticket Volume Service Recovery",
                "keywords": "support tickets frustrated issue escalation service recovery outage bug",
                "text": (
                    "Any customer with 3 or more support tickets in the review window qualifies "
                    "for an immediate Senior Support Engineer callback within 2 business hours, "
                    "a root-cause summary report, and a 90-day Priority Support upgrade at $0 cost."
                ),
            },
            {
                "clause_id": "POL-SUPP-03.2",
                "heading": "Complimentary Tech Support & Security Bundle Trial",
                "keywords": "tech support no online security addon bundle trial protection",
                "text": (
                    "At-risk customers without active Tech Support (or Online Security) may receive "
                    "a 90-day complimentary trial ($0 billing for 3 months, no auto-renewal trap—opt-in "
                    "required to keep). Target outcome: reduce recurring troubleshooting friction."
                ),
            },
            {
                "clause_id": "POL-SUPP-03.3",
                "heading": "Early-Tenure Onboarding Rescue Call",
                "keywords": "new customer early tenure 0-6 months onboarding adoption setup low",
                "text": (
                    "Customers in their first 6 months of tenure flagged Medium or High risk must "
                    "be invited to a complimentary 30-minute Customer Success onboarding tune-up "
                    "within 48 hours to remove setup blockers and establish a quick-win workflow."
                ),
            },
        ],
    },
]


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def assign_tenure_cohort(months: float) -> str:
    if months <= 6:
        return "0–6 mo"
    if months <= 12:
        return "7–12 mo"
    if months <= 24:
        return "13–24 mo"
    if months <= 48:
        return "25–48 mo"
    return "49–72 mo"


def infer_plan_tier(monthly_charges: float) -> str:
    if monthly_charges < 52:
        return "Starter"
    if monthly_charges < 82:
        return "Growth"
    if monthly_charges < 125:
        return "Pro"
    return "Enterprise"


def risk_tier_from_prob(prob: float) -> str:
    if prob >= 0.60:
        return "High"
    if prob >= 0.30:
        return "Medium"
    return "Low"


def risk_color(tier: str) -> str:
    if tier == "High":
        return PALETTE["rose"]
    if tier == "Medium":
        return PALETTE["amber"]
    return PALETTE["teal"]


def format_currency(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    return f"${value:,.0f}"


def get_gemini_api_key() -> str | None:
    """Safely retrieve GEMINI_API_KEY from st.secrets or environment variables."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        pass
    env_key = os.getenv("GEMINI_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    return None


def base_plotly_layout(height: int = 340, margin: dict[str, int] | None = None) -> dict[str, Any]:
    return {
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": margin or {"l": 16, "r": 16, "t": 44, "b": 16},
        "font": {"size": 12},
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    }


def render_kpi_card(label: str, value: str, subtitle: str, accent: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent-color: {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def estimate_clv(monthly_charges: float, tenure_months: float, contract_type: str, churn_prob: float | None = None) -> float:
    """Estimate gross-margin Customer Lifetime Value (CLV)."""
    gross_margin = 0.72
    if churn_prob is not None:
        monthly_churn = max(0.015, min(0.28, churn_prob * 0.14))
        expected_remaining = min(48.0, 1.0 / monthly_churn)
    else:
        base_life = {"Month-to-month": 16.0, "One year": 28.0, "Two year": 42.0}.get(contract_type, 20.0)
        expected_remaining = base_life + min(12.0, tenure_months * 0.15)
    return round(monthly_charges * gross_margin * expected_remaining, 2)


# ---------------------------------------------------------------------------
# 1. Synthetic Dataset Generation (Cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def generate_customer_data(n_rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic 3,000-row Telco/SaaS customer dataset."""
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{10001 + i}" for i in range(n_rows)]
    plan_tier = rng.choice(PLAN_OPTIONS, size=n_rows, p=[0.30, 0.34, 0.24, 0.12])

    contract_probs = {
        "Starter": [0.70, 0.20, 0.10],
        "Growth": [0.55, 0.27, 0.18],
        "Pro": [0.40, 0.32, 0.28],
        "Enterprise": [0.22, 0.33, 0.45],
    }
    contract_type = np.array(
        [rng.choice(CONTRACT_OPTIONS, p=contract_probs[p]) for p in plan_tier]
    )

    # Tenure varies naturally by contract commitment
    tenure_months = np.zeros(n_rows, dtype=int)
    for i, c in enumerate(contract_type):
        if c == "Month-to-month":
            tenure_months[i] = int(np.clip(rng.gamma(shape=1.6, scale=10.5), 1, 72))
        elif c == "One year":
            tenure_months[i] = int(np.clip(rng.normal(loc=30, scale=15), 3, 72))
        else:
            tenure_months[i] = int(np.clip(rng.normal(loc=48, scale=16), 8, 72))

    # Monthly charges anchored to plan tier
    base_price = {
        "Starter": (38.0, 7.5, 24.0, 56.0),
        "Growth": (68.0, 9.0, 48.0, 90.0),
        "Pro": (104.0, 12.0, 78.0, 134.0),
        "Enterprise": (162.0, 22.0, 122.0, 225.0),
    }
    monthly_charges = np.zeros(n_rows)
    for i, p in enumerate(plan_tier):
        mu, sd, lo, hi = base_price[p]
        monthly_charges[i] = np.round(np.clip(rng.normal(mu, sd), lo, hi), 2)

    payment_method = rng.choice(PAYMENT_OPTIONS, size=n_rows, p=[0.33, 0.18, 0.25, 0.24])

    # Tech support & online security higher on longer contracts / higher tiers
    ts_prob = np.where(
        np.isin(plan_tier, ["Pro", "Enterprise"]),
        0.58,
        np.where(contract_type == "Month-to-month", 0.24, 0.42),
    )
    tech_support = np.where(rng.random(n_rows) < ts_prob, "Yes", "No")

    os_prob = np.where(
        np.isin(plan_tier, ["Pro", "Enterprise"]),
        0.62,
        np.where(contract_type == "Month-to-month", 0.26, 0.46),
    )
    online_security = np.where(rng.random(n_rows) < os_prob, "Yes", "No")

    # Support tickets correlated with lacking tech support & early tenure
    ticket_lambda = (
        1.15
        + np.where(tech_support == "No", 0.85, -0.35)
        + np.where(tenure_months <= 12, 0.65, 0.0)
        + np.where(payment_method == "Electronic check", 0.35, 0.0)
    )
    support_tickets = np.clip(rng.poisson(np.maximum(0.3, ticket_lambda)), 0, 9)

    paperless_billing = np.where(
        rng.random(n_rows) < np.where(payment_method == "Electronic check", 0.78, 0.52),
        "Yes",
        "No",
    )

    # Calibrated logistic churn signal matching real SaaS/Telco domain drivers
    logit = (
        -1.55
        + np.where(contract_type == "Month-to-month", 1.25, 0.0)
        + np.where(contract_type == "One year", 0.10, 0.0)
        + np.where(contract_type == "Two year", -1.10, 0.0)
        - 0.036 * tenure_months
        + 0.011 * (monthly_charges - 75.0)
        + 0.46 * (support_tickets - 1.5)
        + np.where(payment_method == "Electronic check", 0.68, 0.0)
        + np.where(payment_method == "Mailed check", 0.18, 0.0)
        + np.where(payment_method == "Bank transfer (auto)", -0.22, 0.0)
        + np.where(payment_method == "Credit card (auto)", -0.30, 0.0)
        + np.where(tech_support == "No", 0.62, -0.38)
        + np.where(online_security == "No", 0.35, -0.22)
        + np.where(plan_tier == "Starter", 0.16, 0.0)
        + np.where(plan_tier == "Enterprise", -0.28, 0.0)
        + rng.normal(0, 0.35, size=n_rows)
    )
    churn_latent_prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n_rows) < churn_latent_prob).astype(int)

    # Realistic RFM behavioral metrics correlated with churn risk
    last_login_days = np.clip(
        np.round(
            np.where(
                churn == 1,
                rng.normal(34, 16, size=n_rows),
                rng.normal(10, 7, size=n_rows),
            )
        ),
        1,
        90,
    ).astype(int)
    usage_score = np.clip(
        np.round(
            np.where(
                churn == 1,
                rng.normal(42, 18, size=n_rows),
                rng.normal(72, 15, size=n_rows),
            )
        ),
        5,
        100,
    ).astype(int)

    total_charges = np.round(
        monthly_charges * tenure_months * rng.uniform(0.95, 1.04, size=n_rows), 2
    )
    clv = np.array(
        [
            estimate_clv(mc, tm, ct, None)
            for mc, tm, ct in zip(monthly_charges, tenure_months, contract_type)
        ]
    )
    tenure_cohort = [assign_tenure_cohort(m) for m in tenure_months]

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "plan_tier": plan_tier,
            "contract_type": contract_type,
            "tenure_months": tenure_months,
            "tenure_cohort": tenure_cohort,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "payment_method": payment_method,
            "tech_support": tech_support,
            "online_security": online_security,
            "paperless_billing": paperless_billing,
            "support_tickets": support_tickets,
            "last_login_days": last_login_days,
            "usage_score": usage_score,
            "clv": clv,
            "churn": churn,
        }
    )
    return df


# ---------------------------------------------------------------------------
# 2. In-Memory SQLite Analytics Engine
# ---------------------------------------------------------------------------
SQL_QUERIES: dict[str, dict[str, str]] = {
    "RFM Segmentation (NTILE Window Functions)": {
        "description": "Scores Recency (last login), Frequency (usage score), and Monetary (monthly charges) into quintiles using SQLite NTILE(5) window functions.",
        "sql": """WITH rfm_scores AS (
    SELECT
        customer_id,
        monthly_charges,
        clv,
        churn,
        NTILE(5) OVER (ORDER BY last_login_days DESC) AS r_score,
        NTILE(5) OVER (ORDER BY usage_score ASC)      AS f_score,
        NTILE(5) OVER (ORDER BY monthly_charges ASC)  AS m_score
    FROM customers
),
segmented AS (
    SELECT
        *,
        CASE
            WHEN r_score >= 4 AND f_score >= 4 THEN 'Champions'
            WHEN r_score >= 3 AND f_score >= 3 AND m_score >= 3 THEN 'Loyal'
            WHEN r_score <= 2 AND m_score >= 3 THEN 'At Risk'
            WHEN r_score >= 3 AND f_score <= 2 THEN 'New / Promising'
            ELSE 'Dormant'
        END AS rfm_segment
    FROM rfm_scores
)
SELECT
    rfm_segment AS segment,
    COUNT(*) AS customers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_pct,
    ROUND(AVG(monthly_charges), 2) AS avg_mrr,
    ROUND(AVG(clv), 0) AS avg_clv,
    ROUND(100.0 * AVG(churn), 1) AS churn_rate_pct,
    ROUND(SUM(CASE WHEN churn = 1 THEN monthly_charges ELSE 0 END), 0) AS mrr_at_risk
FROM segmented
GROUP BY rfm_segment
ORDER BY mrr_at_risk DESC;""",
    },
    "Contract & Tenure Cohort Churn (CTEs + RANK)": {
        "description": "Ranks contract-by-tenure cohorts by churn rate and calculates each cohort's share of total revenue exposure.",
        "sql": """WITH cohort_stats AS (
    SELECT
        contract_type,
        tenure_cohort,
        COUNT(*) AS customers,
        SUM(churn) AS churned_customers,
        ROUND(100.0 * AVG(churn), 1) AS churn_rate_pct,
        ROUND(SUM(monthly_charges), 0) AS total_mrr,
        ROUND(SUM(CASE WHEN churn = 1 THEN monthly_charges ELSE 0 END), 0) AS mrr_at_risk
    FROM customers
    GROUP BY contract_type, tenure_cohort
)
SELECT
    RANK() OVER (ORDER BY churn_rate_pct DESC) AS risk_rank,
    contract_type,
    tenure_cohort,
    customers,
    churned_customers,
    churn_rate_pct,
    total_mrr,
    mrr_at_risk,
    ROUND(100.0 * mrr_at_risk / NULLIF(SUM(mrr_at_risk) OVER (), 0), 1) AS pct_of_total_risk
FROM cohort_stats
ORDER BY risk_rank ASC
LIMIT 12;""",
    },
    "High-Risk Cohorts & Cumulative Revenue Exposure": {
        "description": "Identifies the highest-exposure combinations of contract, tech support, and payment method with a running cumulative share of at-risk MRR.",
        "sql": """WITH risk_groups AS (
    SELECT
        contract_type,
        tech_support,
        payment_method,
        COUNT(*) AS customers,
        ROUND(100.0 * AVG(churn), 1) AS churn_rate_pct,
        ROUND(SUM(CASE WHEN churn = 1 THEN monthly_charges ELSE 0 END), 0) AS mrr_at_risk
    FROM customers
    GROUP BY contract_type, tech_support, payment_method
    HAVING COUNT(*) >= 15
)
SELECT
    contract_type,
    tech_support,
    payment_method,
    customers,
    churn_rate_pct,
    mrr_at_risk,
    ROUND(
        100.0 * SUM(mrr_at_risk) OVER (
            ORDER BY mrr_at_risk DESC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) / NULLIF(SUM(mrr_at_risk) OVER (), 0),
        1
    ) AS cumulative_risk_share_pct
FROM risk_groups
ORDER BY mrr_at_risk DESC
LIMIT 10;""",
    },
    "Support Ticket Friction vs. Portfolio Baseline": {
        "description": "Uses window AVG() to compare churn rate by support ticket bucket against the overall portfolio average.",
        "sql": """WITH ticket_buckets AS (
    SELECT
        CASE
            WHEN support_tickets = 0 THEN '0 tickets'
            WHEN support_tickets <= 2 THEN '1–2 tickets'
            WHEN support_tickets <= 4 THEN '3–4 tickets'
            ELSE '5+ tickets'
        END AS ticket_bucket,
        CASE
            WHEN support_tickets = 0 THEN 1
            WHEN support_tickets <= 2 THEN 2
            WHEN support_tickets <= 4 THEN 3
            ELSE 4
        END AS sort_order,
        monthly_charges,
        clv,
        churn
    FROM customers
),
baseline AS (
    SELECT ROUND(100.0 * AVG(churn), 1) AS portfolio_churn_pct
    FROM customers
)
SELECT
    t.ticket_bucket,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(t.churn), 1) AS churn_rate_pct,
    b.portfolio_churn_pct,
    ROUND(100.0 * AVG(t.churn) - b.portfolio_churn_pct, 1) AS delta_vs_baseline_pp,
    ROUND(AVG(t.clv), 0) AS avg_clv,
    ROUND(SUM(CASE WHEN t.churn = 1 THEN t.monthly_charges ELSE 0 END), 0) AS mrr_at_risk
FROM ticket_buckets t
CROSS JOIN baseline b
GROUP BY t.ticket_bucket, t.sort_order, b.portfolio_churn_pct
ORDER BY t.sort_order;""",
    },
}


def run_sqlite_query(df: pd.DataFrame, sql: str) -> tuple[pd.DataFrame, float]:
    """Load the active DataFrame into an in-memory SQLite database and execute SQL."""
    start = time.perf_counter()
    conn = sqlite3.connect(":memory:")
    try:
        df.to_sql("customers", conn, index=False, if_exists="replace")
        result = pd.read_sql_query(sql, conn)
    finally:
        conn.close()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result, elapsed_ms


# ---------------------------------------------------------------------------
# 3. ML Training & Per-Customer Driver Attribution (Cached)
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


@st.cache_resource(show_spinner=False)
def train_churn_models(df: pd.DataFrame) -> dict[str, Any]:
    """Train & benchmark Logistic Regression, Random Forest, and XGBoost."""
    X = df[MODEL_FEATURES].copy()
    y = df["churn"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    model_specs: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=180,
            max_depth=8,
            min_samples_leaf=8,
            random_state=42,
            n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        ),
    }

    pipelines: dict[str, Pipeline] = {}
    metrics_rows: list[dict[str, Any]] = []
    roc_curves: dict[str, dict[str, Any]] = {}

    for name, estimator in model_specs.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.50).astype(int)

        auc = roc_auc_score(y_test, probs)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        acc = accuracy_score(y_test, preds)
        fpr, tpr, _ = roc_curve(y_test, probs)

        pipelines[name] = pipe
        metrics_rows.append(
            {
                "Model": name,
                "ROC-AUC": round(float(auc), 4),
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "F1 Score": round(float(f1), 4),
                "Accuracy": round(float(acc), 4),
            }
        )
        roc_curves[name] = {"fpr": fpr, "tpr": tpr, "auc": float(auc)}

    metrics_df = pd.DataFrame(metrics_rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    best_model_name = str(metrics_df.loc[0, "Model"])

    # Compute exact reference mean & log-odds weights from Logistic Regression for local drivers
    lr_pipe = pipelines["Logistic Regression"]
    lr_pre = lr_pipe.named_steps["preprocessor"]
    lr_clf = lr_pipe.named_steps["model"]
    feature_names = list(lr_pre.get_feature_names_out())
    X_train_t = lr_pre.transform(X_train)
    train_mean_vec = np.mean(X_train_t, axis=0)
    lr_coefs = lr_clf.coef_[0]

    # Global feature importance from XGBoost grouped back to clean business features
    xgb_pipe = pipelines["XGBoost"]
    xgb_names = list(xgb_pipe.named_steps["preprocessor"].get_feature_names_out())
    xgb_imp = xgb_pipe.named_steps["model"].feature_importances_
    grouped_imp: dict[str, float] = {}
    for raw_name, val in zip(xgb_names, xgb_imp):
        clean = raw_name.replace("num__", "").replace("cat__", "")
        for feat in MODEL_FEATURES:
            if clean == feat or clean.startswith(f"{feat}_"):
                grouped_imp[feat] = grouped_imp.get(feat, 0.0) + float(val)
                break
    imp_df = pd.DataFrame(
        [
            {"Feature": k.replace("_", " ").title(), "ImportancePct": round(v * 100, 1)}
            for k, v in grouped_imp.items()
        ]
    ).sort_values("ImportancePct", ascending=True)

    # Pre-serialize best pipeline using joblib for download button in Tab 4
    model_buffer = io.BytesIO()
    joblib.dump(pipelines[best_model_name], model_buffer)
    best_model_bytes = model_buffer.getvalue()

    return {
        "pipelines": pipelines,
        "metrics_df": metrics_df,
        "roc_curves": roc_curves,
        "best_model_name": best_model_name,
        "lr_feature_names": feature_names,
        "lr_train_mean": train_mean_vec,
        "lr_coefs": lr_coefs,
        "global_importance_df": imp_df,
        "best_model_bytes": best_model_bytes,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


def compute_customer_drivers(
    profile: dict[str, Any],
    bundle: dict[str, Any],
    top_k: int = 5,
) -> pd.DataFrame:
    """Compute exact additive log-odds contribution vs average customer (linear SHAP)."""
    lr_pipe = bundle["pipelines"]["Logistic Regression"]
    x_df = pd.DataFrame([{k: profile[k] for k in MODEL_FEATURES}])
    x_t = lr_pipe.named_steps["preprocessor"].transform(x_df)[0]
    contribs = (x_t - bundle["lr_train_mean"]) * bundle["lr_coefs"]
    names = bundle["lr_feature_names"]

    # Group one-hot indicators back into their original feature so each driver appears once
    grouped: dict[str, float] = {}
    for raw_name, c in zip(names, contribs):
        clean = raw_name.replace("num__", "").replace("cat__", "")
        for feat in MODEL_FEATURES:
            if clean == feat or clean.startswith(f"{feat}_"):
                grouped[feat] = grouped.get(feat, 0.0) + float(c)
                break

    display_map = {
        "tenure_months": f"Tenure ({int(profile['tenure_months'])} mo)",
        "monthly_charges": f"Monthly Charges (${float(profile['monthly_charges']):.0f})",
        "support_tickets": f"Support Tickets ({int(profile['support_tickets'])})",
        "contract_type": f"Contract: {profile['contract_type']}",
        "payment_method": f"Payment: {profile['payment_method']}",
        "tech_support": f"Tech Support: {profile['tech_support']}",
        "online_security": f"Online Security: {profile['online_security']}",
        "plan_tier": f"Plan Tier: {profile['plan_tier']}",
    }

    rows = [
        {
            "Driver": display_map[feat],
            "RawFeature": feat,
            "Impact": round(val, 4),
            "AbsImpact": abs(val),
            "Direction": "Increases Risk" if val > 0 else "Lowers Risk",
        }
        for feat, val in grouped.items()
    ]
    out = (
        pd.DataFrame(rows)
        .sort_values("AbsImpact", ascending=False)
        .head(top_k)
        .sort_values("Impact", ascending=True)
        .reset_index(drop=True)
    )
    return out


# ---------------------------------------------------------------------------
# 4. TF-IDF Policy Retrieval & AI Retention Copilot
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def build_policy_retriever() -> tuple[list[dict[str, str]], TfidfVectorizer, Any]:
    """Index all company retention policy clauses with TF-IDF."""
    chunks: list[dict[str, str]] = []
    corpus: list[str] = []
    for doc in POLICY_DOCUMENTS:
        for clause in doc["clauses"]:
            chunks.append(
                {
                    "doc_id": doc["doc_id"],
                    "doc_title": doc["title"],
                    "clause_id": clause["clause_id"],
                    "heading": clause["heading"],
                    "text": clause["text"],
                }
            )
            corpus.append(
                f"{doc['title']} {clause['heading']} {clause['keywords']} {clause['text']}"
            )
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    return chunks, vectorizer, matrix


def retrieve_relevant_policies(
    profile: dict[str, Any],
    drivers_df: pd.DataFrame,
    churn_prob: float,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve the top-K relevant policy clauses via TF-IDF cosine similarity."""
    chunks, vectorizer, matrix = build_policy_retriever()

    query_terms = [
        profile["contract_type"],
        profile["payment_method"],
        profile["plan_tier"],
        f"tech support {profile['tech_support']}",
        f"online security {profile['online_security']}",
    ]
    if profile["contract_type"] == "Month-to-month":
        query_terms.append("annual contract conversion discount lock-in switch")
    if int(profile["support_tickets"]) >= 3:
        query_terms.append("support tickets escalation service recovery callback priority")
    if str(profile["tech_support"]) == "No":
        query_terms.append("complimentary tech support trial upgrade")
    if str(profile["payment_method"]) in {"Electronic check", "Mailed check"}:
        query_terms.append("electronic check mailed check autopay statement credit late fee billing")
    if int(profile["tenure_months"]) <= 6:
        query_terms.append("new customer early tenure onboarding tune-up")
    if int(profile["tenure_months"]) >= 24:
        query_terms.append("tenure milestone loyal credit rate lock")
    if float(profile["monthly_charges"]) >= 95:
        query_terms.append("high value clv monthly charges price right-size discount approval")
    if churn_prob >= 0.60:
        query_terms.append("high risk discount approval cap manager")

    for _, row in drivers_df.iterrows():
        if row["Impact"] > 0:
            query_terms.append(str(row["Driver"]))

    query_text = " ".join(query_terms)
    q_vec = vectorizer.transform([query_text])
    sims = cosine_similarity(q_vec, matrix).flatten()
    ranked_idx = np.argsort(sims)[::-1][:top_k]

    results = []
    for idx in ranked_idx:
        item = dict(chunks[int(idx)])
        item["score"] = float(sims[int(idx)])
        results.append(item)
    return results


def build_grounded_fallback_response(
    profile: dict[str, Any],
    churn_prob: float,
    risk_tier: str,
    clv: float,
    retrieved: list[dict[str, Any]],
    tone: str,
) -> dict[str, Any]:
    """Generate a personalized, policy-cited retention offer without external API calls."""
    cust_id = profile.get("customer_id", "Valued Customer")
    contract = str(profile["contract_type"])
    tenure = int(profile["tenure_months"])
    mrr = float(profile["monthly_charges"])
    tickets = int(profile["support_tickets"])
    pay = str(profile["payment_method"])
    tech_sup = str(profile["tech_support"])

    offer_bullets: list[str] = []
    approval_level = "Self-Serve (Retention Rep)"
    cited_ids = [r["clause_id"] for r in retrieved]
    all_offer_citations: list[str] = []

    if contract == "Month-to-month" and churn_prob >= 0.50:
        if clv >= 2500 and risk_tier == "High":
            disc_pct = 20
            approval_level = "Manager Approval Required"
            cit = "POL-DISC-01.1 / POL-DISC-01.2"
        else:
            disc_pct = 15
            cit = "POL-DISC-01.1"
        monthly_save = round(mrr * disc_pct / 100.0, 2)
        offer_bullets.append(
            f"**{disc_pct}% annual-plan discount** (save **${monthly_save:.2f}/mo**, "
            f"${monthly_save * 12:.0f}/yr) when moving from Month-to-month to a One year plan *(ref: `{cit}`)*."
        )
        all_offer_citations.append(cit)
    elif tenure >= 24:
        credit = 50 if mrr >= 100 else 25
        offer_bullets.append(
            f"**${credit} loyalty goodwill credit** on the next invoice plus a **12-month rate-lock guarantee** *(ref: `POL-DISC-01.4`)*."
        )
        all_offer_citations.append("POL-DISC-01.4")
    else:
        offer_bullets.append(
            "**Complimentary plan right-sizing review** to ensure you're only paying for capacity you actively use *(ref: `POL-DISC-01.3`)*."
        )
        all_offer_citations.append("POL-DISC-01.3")

    if tickets >= 3:
        offer_bullets.append(
            f"**Senior Support Engineer callback within 2 business hours** + root-cause summary + **90-day Priority Support ($0)** *(ref: `POL-SUPP-03.1`)*."
        )
        all_offer_citations.append("POL-SUPP-03.1")
    elif tech_sup == "No":
        offer_bullets.append(
            "**90-day complimentary Tech Support trial ($0, opt-in only)** to streamline setup and troubleshooting *(ref: `POL-SUPP-03.2`)*."
        )
        all_offer_citations.append("POL-SUPP-03.2")

    if pay in {"Electronic check", "Mailed check"}:
        offer_bullets.append(
            "**One-time $15 statement credit** for switching to AutoPay (Credit Card or Bank Transfer) plus waiver of up to $20 in late fees if applicable *(ref: `POL-BILL-02.1`)*."
        )
        all_offer_citations.append("POL-BILL-02.1")

    if tenure <= 6 and risk_tier in {"Medium", "High"}:
        offer_bullets.append(
            "**Complimentary 30-minute onboarding tune-up call** within 48 hours *(ref: `POL-SUPP-03.3`)*."
        )
        all_offer_citations.append("POL-SUPP-03.3")

    # Adjust opening/closing for tone
    if tone == "Executive & Concise":
        subject = f"Account Review & Dedicated Retention Options for {cust_id}"
        opening = (
            f"Hello,\n\n"
            f"I'm reaching out directly regarding account **{cust_id}** ({profile['plan_tier']} tier, {tenure} months with us). "
            f"Our account health review flagged friction that we want to address proactively—without adding extra cost or administrative overhead."
        )
        closing = (
            "Reply directly with a preferred 15-minute window this week, or confirm which option above "
            "you'd like us to apply immediately.\n\nBest regards,\nCustomer Success & Revenue Retention Team"
        )
    elif tone == "Direct & Value-Focused":
        subject = f"Lower Your Monthly Rate & Upgrade Support — Account {cust_id}"
        opening = (
            f"Hi there,\n\n"
            f"We've put together a targeted value package for account **{cust_id}** "
            f"(currently **${mrr:.2f}/mo** on a **{contract}** plan) based on your usage and recent account activity:"
        )
        closing = (
            "No hidden auto-renewals—just reply **YES** to lock in the package or book a quick walkthrough.\n\n"
            "Cheers,\nRetention Desk"
        )
    else:  # Empathetic & Consultative
        subject = f"Checking In on Your Experience + Exclusive Options for {cust_id}"
        opening = (
            f"Hi there,\n\n"
            f"Thank you for being with us for **{tenure} month{'s' if tenure != 1 else ''}** on our **{profile['plan_tier']}** plan. "
            + (
                f"I noticed your account logged **{tickets} support tickets** recently—we're sorry for the friction, and we want to make it right. "
                if tickets >= 3
                else "We want to make sure you're getting the strongest possible value and support experience from day one. "
            )
            + "Here are the personalized options approved for your account:"
        )
        closing = (
            "Please let me know what works best for your team, or reply with a good time for a brief call. "
            "I'm happy to handle the entire setup on your behalf.\n\nWarm regards,\nCustomer Retention Specialist"
        )

    bullet_plain = "\n".join(f"- {b.replace('**', '').replace('`', '').replace('*', '')}" for b in offer_bullets)
    opening_plain = opening.replace("**", "")
    closing_plain = closing.replace("**", "")
    email_body = f"Subject: {subject}\n\n{opening_plain}\n\n{bullet_plain}\n\n{closing_plain}"

    unique_cites = sorted(set(cited_ids + [c.split(" / ")[0] for c in all_offer_citations]))
    summary_lines = "\n".join(f"- {b}" for b in offer_bullets)

    return {
        "mode": "Grounded Policy Engine (Built-In Fallback)",
        "approval_level": approval_level,
        "recommended_offer": summary_lines,
        "email_draft": email_body,
        "citations": unique_cites,
        "notice": None,
    }


def generate_retention_plan(
    profile: dict[str, Any],
    churn_prob: float,
    risk_tier: str,
    clv: float,
    drivers_df: pd.DataFrame,
    retrieved: list[dict[str, Any]],
    tone: str,
) -> dict[str, Any]:
    """Generate retention email & offer via Gemini API when configured, else grounded fallback."""
    api_key = get_gemini_api_key()
    fallback = build_grounded_fallback_response(
        profile, churn_prob, risk_tier, clv, retrieved, tone
    )
    if not api_key:
        return fallback

    policy_context = "\n\n".join(
        f"[{r['clause_id']}] {r['heading']} ({r['doc_title']}): {r['text']}"
        for r in retrieved
    )
    drivers_text = ", ".join(
        f"{r['Driver']} ({'+' if r['Impact'] > 0 else ''}{r['Impact']:.2f})"
        for _, r in drivers_df.iterrows()
    )

    prompt = f"""You are an enterprise Customer Retention & Revenue Copilot.
Generate a concise, grounded retention recommendation and personalized customer email.

STRICT GROUNDING RULES:
- Cite ONLY the policy clause IDs provided below.
- Do NOT invent discounts, refunds, or SLAs outside the provided clauses.
- Keep the email customer-ready (do NOT mention internal churn probability scores or ML models in the email).

CUSTOMER PROFILE:
- Customer ID: {profile.get('customer_id', 'Custom Prospect')}
- Plan Tier: {profile['plan_tier']}
- Contract Type: {profile['contract_type']}
- Tenure: {profile['tenure_months']} months
- Monthly Charges: ${float(profile['monthly_charges']):.2f}
- Estimated CLV: ${clv:,.0f}
- Support Tickets: {profile['support_tickets']}
- Payment Method: {profile['payment_method']}
- Tech Support: {profile['tech_support']}
- Internal Risk Tier: {risk_tier} ({churn_prob * 100:.1f}%)
- Top Risk Drivers: {drivers_text}
- Requested Tone: {tone}

RETRIEVED COMPANY POLICY CLAUSES:
{policy_context}

OUTPUT FORMAT:
Start with a short section "### Recommended Offer & Approval" (2-3 crisp bullets citing exact clause IDs in brackets), then "---", then "### Personalized Email Draft" starting with "Subject: ...".
"""

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.35, "maxOutputTokens": 700},
    }

    try:
        resp = requests.post(url, json=payload, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
            .strip()
        )
        if not text:
            raise ValueError("Empty response from Gemini API.")

        if "### Personalized Email Draft" in text:
            offer_part, email_part = text.split("### Personalized Email Draft", 1)
            offer_part = offer_part.replace("### Recommended Offer & Approval", "").replace("---", "").strip()
            email_part = email_part.strip()
        else:
            offer_part = fallback["recommended_offer"]
            email_part = text

        return {
            "mode": "Gemini API (gemini-2.5-flash • Live RAG)",
            "approval_level": fallback["approval_level"],
            "recommended_offer": offer_part,
            "email_draft": email_part,
            "citations": [r["clause_id"] for r in retrieved],
            "notice": None,
        }
    except Exception as exc:
        fallback["notice"] = f"Live Gemini call unavailable ({exc.__class__.__name__}); switched cleanly to the grounded policy engine."
        return fallback


# ---------------------------------------------------------------------------
# App Bootstrap
# ---------------------------------------------------------------------------
df_all = generate_customer_data(n_rows=3000, seed=42)
ml_bundle = train_churn_models(df_all)
gemini_configured = get_gemini_api_key() is not None

# Pre-seed an illustrative high-risk customer so Tab 3 works instantly on first click
default_high_risk_row = (
    df_all[
        (df_all["contract_type"] == "Month-to-month")
        & (df_all["support_tickets"] >= 3)
        & (df_all["tech_support"] == "No")
    ]
    .sort_values("monthly_charges", ascending=False)
    .iloc[0]
)

if "active_profile" not in st.session_state:
    st.session_state["active_profile"] = {
        "customer_id": str(default_high_risk_row["customer_id"]),
        "plan_tier": str(default_high_risk_row["plan_tier"]),
        "contract_type": str(default_high_risk_row["contract_type"]),
        "tenure_months": int(default_high_risk_row["tenure_months"]),
        "monthly_charges": float(default_high_risk_row["monthly_charges"]),
        "support_tickets": int(default_high_risk_row["support_tickets"]),
        "payment_method": str(default_high_risk_row["payment_method"]),
        "tech_support": str(default_high_risk_row["tech_support"]),
        "online_security": str(default_high_risk_row["online_security"]),
    }

# ---------------------------------------------------------------------------
# Sidebar Filters (Clean & Purposeful)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎛️ Portfolio Filters")
    st.caption("Applies to Tab 1 KPIs, charts, and SQLite analytics.")

    selected_contracts = st.multiselect(
        "Contract Type",
        options=CONTRACT_OPTIONS,
        default=CONTRACT_OPTIONS,
    )
    selected_plans = st.multiselect(
        "Plan Tier",
        options=PLAN_OPTIONS,
        default=PLAN_OPTIONS,
    )

    st.divider()
    st.markdown("### ⚙️ Runtime Status")
    best_name = ml_bundle["best_model_name"]
    best_auc = ml_bundle["metrics_df"].loc[0, "ROC-AUC"]
    st.caption(f"**Dataset:** {len(df_all):,} customers (in-memory SQLite)")
    st.caption(f"**Top Model:** {best_name} (AUC `{best_auc:.3f}`)")
    if gemini_configured:
        st.markdown('<span class="badge badge-low">Gemini API Connected</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge badge-indigo">Policy Fallback Ready</span>', unsafe_allow_html=True)
        st.caption("No `GEMINI_API_KEY` set — Tab 3 uses the built-in grounded policy engine.")

df_filtered = df_all[
    df_all["contract_type"].isin(selected_contracts)
    & df_all["plan_tier"].isin(selected_plans)
].copy()

# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">Customer Retention &amp; Revenue Copilot</div>
        <p class="hero-subtitle">
            End-to-end decision workspace uniting SQL revenue analytics, real-time churn modeling,
            per-customer risk attribution, and policy-grounded AI retention outreach.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if df_filtered.empty:
    st.warning("No customers match the current sidebar filters. Please select at least one Contract Type and Plan Tier.")
    st.stop()

# ---------------------------------------------------------------------------
# 4 Core Tabs
# ---------------------------------------------------------------------------
tab_kpi, tab_predict, tab_copilot, tab_arch = st.tabs(
    [
        "📊 KPI Overview & SQL",
        "🎯 Churn Predictor & Drivers",
        "🤖 AI Retention Copilot",
        "🧠 Model Performance & Architecture",
    ]
)

# ===========================================================================
# TAB 1: KPI Overview & SQL Analytics (Data Analyst Layer)
# ===========================================================================
with tab_kpi:
    total_customers = len(df_filtered)
    churned_count = int(df_filtered["churn"].sum())
    retained_count = total_customers - churned_count
    churn_rate = 100.0 * churned_count / total_customers
    total_mrr = float(df_filtered["monthly_charges"].sum())
    mrr_at_risk = float(df_filtered.loc[df_filtered["churn"] == 1, "monthly_charges"].sum())
    mrr_risk_pct = 100.0 * mrr_at_risk / total_mrr if total_mrr > 0 else 0.0
    avg_clv = float(df_filtered["clv"].mean())
    total_clv = float(df_filtered["clv"].sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Customers",
            f"{total_customers:,}",
            f"{retained_count:,} retained • {churned_count:,} churned",
            PALETTE["primary"],
        )
    with k2:
        render_kpi_card(
            "Active Churn Rate",
            f"{churn_rate:.1f}%",
            f"Baseline portfolio: {100 * df_all['churn'].mean():.1f}%",
            PALETTE["rose"] if churn_rate >= 28 else PALETTE["amber"],
        )
    with k3:
        render_kpi_card(
            "Monthly Revenue at Risk",
            format_currency(mrr_at_risk),
            f"{mrr_risk_pct:.1f}% of {format_currency(total_mrr)} total MRR",
            PALETTE["amber"],
        )
    with k4:
        render_kpi_card(
            "Avg Customer Lifetime Value",
            format_currency(avg_clv),
            f"Total CLV pool: {format_currency(total_clv)}",
            PALETTE["teal"],
        )

    # Row 1 charts
    c1, c2 = st.columns(2)
    with c1:
        contract_agg = (
            df_filtered.groupby("contract_type", as_index=False)
            .agg(customers=("customer_id", "count"), churn_rate=("churn", lambda s: 100.0 * s.mean()))
        )
        contract_agg["contract_type"] = pd.Categorical(
            contract_agg["contract_type"], categories=CONTRACT_OPTIONS, ordered=True
        )
        contract_agg = contract_agg.sort_values("contract_type")

        fig_contract = go.Figure(
            data=[
                go.Bar(
                    x=contract_agg["contract_type"].astype(str),
                    y=contract_agg["churn_rate"],
                    text=[f"{v:.1f}%" for v in contract_agg["churn_rate"]],
                    textposition="outside",
                    marker_color=[PALETTE["rose"], PALETTE["amber"], PALETTE["teal"]][: len(contract_agg)],
                    customdata=contract_agg["customers"],
                    hovertemplate="<b>%{x}</b><br>Churn Rate: %{y:.1f}%<br>Customers: %{customdata:,}<extra></extra>",
                )
            ]
        )
        fig_contract.update_layout(
            **base_plotly_layout(height=340),
            title="Churn Rate by Contract Type",
            yaxis=dict(
                title="Churn Rate (%)",
                range=[0, max(50, float(contract_agg["churn_rate"].max()) * 1.25)],
                gridcolor=PALETTE["muted_grid"],
            ),
            xaxis=dict(title=""),
        )
        st.plotly_chart(fig_contract, use_container_width=True)

    with c2:
        tenure_agg = (
            df_filtered.groupby("tenure_cohort", as_index=False)
            .agg(customers=("customer_id", "count"), churn_rate=("churn", lambda s: 100.0 * s.mean()))
        )
        tenure_agg["tenure_cohort"] = pd.Categorical(
            tenure_agg["tenure_cohort"], categories=TENURE_ORDER, ordered=True
        )
        tenure_agg = tenure_agg.sort_values("tenure_cohort")

        fig_tenure = go.Figure(
            data=[
                go.Bar(
                    x=tenure_agg["tenure_cohort"].astype(str),
                    y=tenure_agg["churn_rate"],
                    text=[f"{v:.1f}%" for v in tenure_agg["churn_rate"]],
                    textposition="outside",
                    marker=dict(
                        color=tenure_agg["churn_rate"],
                        colorscale=[[0.0, PALETTE["teal"]], [0.5, PALETTE["amber"]], [1.0, PALETTE["rose"]]],
                    ),
                    customdata=tenure_agg["customers"],
                    hovertemplate="<b>%{x}</b><br>Churn Rate: %{y:.1f}%<br>Customers: %{customdata:,}<extra></extra>",
                )
            ]
        )
        fig_tenure.update_layout(
            **base_plotly_layout(height=340),
            title="Churn Rate by Tenure Cohort",
            yaxis=dict(
                title="Churn Rate (%)",
                range=[0, max(50, float(tenure_agg["churn_rate"].max()) * 1.25)],
                gridcolor=PALETTE["muted_grid"],
            ),
            xaxis=dict(title=""),
        )
        st.plotly_chart(fig_tenure, use_container_width=True)

    # Row 2 charts
    c3, c4 = st.columns(2)
    with c3:
        tmp_rev = df_filtered.assign(
            retained_mrr=np.where(df_filtered["churn"] == 0, df_filtered["monthly_charges"], 0.0),
            at_risk_mrr=np.where(df_filtered["churn"] == 1, df_filtered["monthly_charges"], 0.0),
        )
        rev_agg = tmp_rev.groupby("plan_tier", as_index=False)[["retained_mrr", "at_risk_mrr"]].sum()
        rev_agg["plan_tier"] = pd.Categorical(rev_agg["plan_tier"], categories=PLAN_OPTIONS, ordered=True)
        rev_agg = rev_agg.sort_values("plan_tier")

        fig_rev = go.Figure(
            data=[
                go.Bar(
                    name="Retained MRR",
                    x=rev_agg["plan_tier"].astype(str),
                    y=rev_agg["retained_mrr"],
                    marker_color=PALETTE["teal"],
                    hovertemplate="<b>%{x}</b><br>Retained MRR: $%{y:,.0f}<extra></extra>",
                ),
                go.Bar(
                    name="At-Risk MRR (Churned)",
                    x=rev_agg["plan_tier"].astype(str),
                    y=rev_agg["at_risk_mrr"],
                    marker_color=PALETTE["rose"],
                    hovertemplate="<b>%{x}</b><br>At-Risk MRR: $%{y:,.0f}<extra></extra>",
                ),
            ]
        )
        fig_rev.update_layout(
            **base_plotly_layout(height=340),
            barmode="stack",
            title="Monthly Revenue vs. At-Risk Revenue by Plan",
            yaxis=dict(title="Monthly Revenue ($)", gridcolor=PALETTE["muted_grid"]),
            xaxis=dict(title=""),
        )
        st.plotly_chart(fig_rev, use_container_width=True)

    with c4:
        rfm_df, _ = run_sqlite_query(
            df_filtered, SQL_QUERIES["RFM Segmentation (NTILE Window Functions)"]["sql"]
        )
        rfm_plot = rfm_df.sort_values("customers", ascending=True)
        fig_rfm = go.Figure(
            data=[
                go.Bar(
                    x=rfm_plot["customers"],
                    y=rfm_plot["segment"],
                    orientation="h",
                    text=[
                        f"{int(cnt):,} ({cr:.1f}% churn)"
                        for cnt, cr in zip(rfm_plot["customers"], rfm_plot["churn_rate_pct"])
                    ],
                    textposition="outside",
                    marker=dict(
                        color=rfm_plot["churn_rate_pct"],
                        colorscale=[[0.0, PALETTE["teal"]], [0.5, PALETTE["amber"]], [1.0, PALETTE["rose"]]],
                        colorbar=dict(title="Churn %", len=0.75),
                    ),
                    hovertemplate="<b>%{y}</b><br>Customers: %{x:,}<br>Churn Rate: %{marker.color:.1f}%<extra></extra>",
                )
            ]
        )
        fig_rfm.update_layout(
            **base_plotly_layout(height=340, margin={"l": 16, "r": 36, "t": 44, "b": 16}),
            title="RFM Segment Breakdown (SQLite NTILE)",
            xaxis=dict(
                title="Customers",
                range=[0, float(rfm_plot["customers"].max()) * 1.48],
                gridcolor=PALETTE["muted_grid"],
            ),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig_rfm, use_container_width=True)

    # Interactive SQL Query Viewer
    st.divider()
    st.subheader("Interactive SQL Query Viewer (In-Memory SQLite)")
    selected_sql_name = st.selectbox(
        "Choose an analytical query to run live against the filtered customer table (`customers`):",
        options=list(SQL_QUERIES.keys()),
    )
    query_meta = SQL_QUERIES[selected_sql_name]
    st.caption(query_meta["description"])

    sql_result, elapsed_ms = run_sqlite_query(df_filtered, query_meta["sql"])
    sql_col1, sql_col2 = st.columns([1.05, 1.15])
    with sql_col1:
        st.code(query_meta["sql"], language="sql")
    with sql_col2:
        st.caption(f"Executed on **{len(df_filtered):,}** rows in **{elapsed_ms:.1f} ms** • Returned **{len(sql_result)}** rows")
        st.dataframe(sql_result, use_container_width=True, hide_index=True)
        st.download_button(
            label="⬇️ Download Query Result (CSV)",
            data=sql_result.to_csv(index=False).encode("utf-8"),
            file_name="sql_analytics_output.csv",
            mime="text/csv",
        )


# ===========================================================================
# TAB 2: Churn Predictor & Drivers (Data Scientist Layer)
# ===========================================================================
with tab_predict:
    top_ctrl1, top_ctrl2 = st.columns([1.5, 1.0])
    with top_ctrl1:
        input_mode = st.radio(
            "Select Customer Input Mode",
            options=["Existing Customer", "Custom Customer Details"],
            horizontal=True,
        )
    with top_ctrl2:
        active_model_name = st.selectbox(
            "Scoring Model",
            options=list(ml_bundle["metrics_df"]["Model"]),
            index=0,
        )
    active_pipe = ml_bundle["pipelines"][active_model_name]

    if input_mode == "Existing Customer":
        # Prioritize customers inside filtered view if available
        id_pool = df_filtered["customer_id"].tolist() if len(df_filtered) > 0 else df_all["customer_id"].tolist()
        default_id = st.session_state["active_profile"].get("customer_id")
        default_idx = id_pool.index(default_id) if default_id in id_pool else 0

        selected_id = st.selectbox("Select Customer ID", options=id_pool, index=default_idx)
        row = df_all.loc[df_all["customer_id"] == selected_id].iloc[0]

        profile = {
            "customer_id": str(row["customer_id"]),
            "plan_tier": str(row["plan_tier"]),
            "contract_type": str(row["contract_type"]),
            "tenure_months": int(row["tenure_months"]),
            "monthly_charges": float(row["monthly_charges"]),
            "support_tickets": int(row["support_tickets"]),
            "payment_method": str(row["payment_method"]),
            "tech_support": str(row["tech_support"]),
            "online_security": str(row["online_security"]),
        }
        actual_label = "Churned (1)" if int(row["churn"]) == 1 else "Retained (0)"
        st.caption(
            f"**Snapshot:** Plan `{profile['plan_tier']}` • Contract `{profile['contract_type']}` • "
            f"Tenure `{profile['tenure_months']} mo` • MRR `${profile['monthly_charges']:.2f}` • "
            f"Tickets `{profile['support_tickets']}` • Payment `{profile['payment_method']}` • "
            f"Tech Support `{profile['tech_support']}` • Historical Status: **{actual_label}**"
        )
    else:
        st.markdown("##### Enter Custom Customer Details")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            c_tenure = st.slider("Tenure (months)", 1, 72, int(st.session_state["active_profile"]["tenure_months"]))
            c_mrr = st.number_input(
                "Monthly Charges ($)",
                min_value=15.0,
                max_value=300.0,
                value=float(st.session_state["active_profile"]["monthly_charges"]),
                step=5.0,
            )
        with f2:
            c_contract = st.selectbox(
                "Contract Type",
                CONTRACT_OPTIONS,
                index=CONTRACT_OPTIONS.index(st.session_state["active_profile"]["contract_type"]),
            )
            c_tickets = st.slider("Support Tickets", 0, 9, int(st.session_state["active_profile"]["support_tickets"]))
        with f3:
            c_payment = st.selectbox(
                "Payment Method",
                PAYMENT_OPTIONS,
                index=PAYMENT_OPTIONS.index(st.session_state["active_profile"]["payment_method"]),
            )
            c_tech = st.selectbox(
                "Tech Support",
                YES_NO_OPTIONS,
                index=YES_NO_OPTIONS.index(st.session_state["active_profile"]["tech_support"]),
            )
        with f4:
            c_sec = st.selectbox(
                "Online Security",
                YES_NO_OPTIONS,
                index=YES_NO_OPTIONS.index(st.session_state["active_profile"]["online_security"]),
            )
            inferred_tier = infer_plan_tier(c_mrr)
            c_plan = st.selectbox(
                "Plan Tier",
                PLAN_OPTIONS,
                index=PLAN_OPTIONS.index(inferred_tier),
            )

        profile = {
            "customer_id": "CUSTOM-PROFILE",
            "plan_tier": c_plan,
            "contract_type": c_contract,
            "tenure_months": int(c_tenure),
            "monthly_charges": float(c_mrr),
            "support_tickets": int(c_tickets),
            "payment_method": c_payment,
            "tech_support": c_tech,
            "online_security": c_sec,
        }

    # Persist evaluated customer so Tab 3 syncs seamlessly
    st.session_state["active_profile"] = profile

    input_df = pd.DataFrame([{k: profile[k] for k in MODEL_FEATURES}])
    churn_prob = float(active_pipe.predict_proba(input_df)[0, 1])
    tier = risk_tier_from_prob(churn_prob)
    badge_cls = {"Low": "badge-low", "Medium": "badge-medium", "High": "badge-high"}[tier]
    est_clv = estimate_clv(
        profile["monthly_charges"], profile["tenure_months"], profile["contract_type"], churn_prob
    )
    annual_risk = profile["monthly_charges"] * 12.0 * churn_prob
    drivers_df = compute_customer_drivers(profile, ml_bundle, top_k=5)

    res_left, res_right = st.columns([1.0, 1.25])
    with res_left:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=churn_prob * 100.0,
                number={"suffix": "%", "valueformat": ".1f"},
                title={"text": f"Churn Probability ({active_model_name})"},
                gauge={
                    "axis": {"range": [0, 100], "ticksuffix": "%"},
                    "bar": {"color": risk_color(tier), "thickness": 0.28},
                    "bgcolor": "rgba(128,128,128,0.10)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 30], "color": "rgba(13, 148, 136, 0.22)"},
                        {"range": [30, 60], "color": "rgba(217, 119, 6, 0.22)"},
                        {"range": [60, 100], "color": "rgba(225, 29, 72, 0.22)"},
                    ],
                    "threshold": {
                        "line": {"color": risk_color(tier), "width": 3},
                        "thickness": 0.80,
                        "value": churn_prob * 100.0,
                    },
                },
            )
        )
        fig_gauge.update_layout(**base_plotly_layout(height=280, margin={"l": 20, "r": 20, "t": 50, "b": 10}))
        st.plotly_chart(fig_gauge, use_container_width=True)

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"**Risk Tier**<br><span class='badge {badge_cls}'>{tier} Risk</span>", unsafe_allow_html=True)
        with m2:
            st.metric("Expected Annual Loss", f"${annual_risk:,.0f}")
        with m3:
            st.metric("Estimated CLV", f"${est_clv:,.0f}")

    with res_right:
        colors = [PALETTE["rose"] if v > 0 else PALETTE["teal"] for v in drivers_df["Impact"]]
        max_abs = max(0.5, float(drivers_df["AbsImpact"].max()) * 1.38)
        fig_drivers = go.Figure(
            data=[
                go.Bar(
                    x=drivers_df["Impact"],
                    y=drivers_df["Driver"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{'+' if v > 0 else ''}{v:.2f}" for v in drivers_df["Impact"]],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Log-Odds Impact vs. Avg: %{x:+.3f}<extra></extra>",
                )
            ]
        )
        fig_drivers.update_layout(
            **base_plotly_layout(height=355, margin={"l": 16, "r": 28, "t": 46, "b": 28}),
            title="Top 5 Customer Risk Drivers (Log-Odds Impact vs. Avg)",
            xaxis=dict(
                title="← Lowers Churn Risk   |   Increases Churn Risk →",
                range=[-max_abs, max_abs],
                zeroline=True,
                zerolinewidth=1.5,
                zerolinecolor="rgba(128,128,128,0.55)",
                gridcolor=PALETTE["muted_grid"],
            ),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig_drivers, use_container_width=True)
        st.caption(
            "Positive (rose) bars push this customer's risk above the average account; "
            "negative (teal) bars protect against churn. Open **AI Retention Copilot** to generate a targeted save offer."
        )

    # Batch CSV Upload & Scoring
    st.divider()
    st.subheader("Batch CSV Upload & Instant Scoring")
    b1, b2 = st.columns([1.2, 1.0])
    with b1:
        st.caption(
            "Upload a CSV containing customer records to score every row instantly with "
            f"**{active_model_name}**. Required columns: `tenure_months`, `monthly_charges`, "
            "`contract_type`, `support_tickets`, `payment_method`, `tech_support`."
        )
    with b2:
        sample_cols = ["customer_id"] + MODEL_FEATURES
        sample_df = df_all.sample(15, random_state=7)[sample_cols].reset_index(drop=True)
        st.download_button(
            label="⬇️ Download Sample Template CSV (15 rows)",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_customers_template.csv",
            mime="text/csv",
        )

    uploaded_csv = st.file_uploader("Upload Customer CSV", type=["csv"], label_visibility="collapsed")
    if uploaded_csv is not None:
        try:
            batch_df = pd.read_csv(uploaded_csv)
            batch_df.columns = [c.strip().lower() for c in batch_df.columns]
            missing = [col for col in CORE_CSV_REQUIRED if col not in batch_df.columns]
            if missing:
                st.error(f"Missing required column(s): {', '.join(missing)}. Download the sample template above.")
            elif batch_df.empty:
                st.warning("The uploaded CSV contains headers but zero customer rows.")
            else:
                work_df = batch_df.copy()
                work_df["tenure_months"] = pd.to_numeric(work_df["tenure_months"], errors="coerce").fillna(12).clip(1, 72)
                work_df["monthly_charges"] = pd.to_numeric(work_df["monthly_charges"], errors="coerce").fillna(65.0).clip(10, 500)
                work_df["support_tickets"] = pd.to_numeric(work_df["support_tickets"], errors="coerce").fillna(1).clip(0, 20)
                if "online_security" not in work_df.columns:
                    work_df["online_security"] = "No"
                if "plan_tier" not in work_df.columns:
                    work_df["plan_tier"] = work_df["monthly_charges"].apply(infer_plan_tier)
                if "customer_id" not in work_df.columns:
                    work_df.insert(0, "customer_id", [f"UPLOAD-{i+1:04d}" for i in range(len(work_df))])

                probs = active_pipe.predict_proba(work_df[MODEL_FEATURES])[:, 1]
                scored_df = work_df.copy()
                scored_df["churn_probability_pct"] = np.round(probs * 100.0, 1)
                scored_df["risk_tier"] = [risk_tier_from_prob(p) for p in probs]
                scored_df["expected_annual_loss"] = np.round(scored_df["monthly_charges"] * 12.0 * probs, 0)
                scored_df["recommended_action"] = np.where(
                    scored_df["risk_tier"] == "High",
                    "Immediate outreach + policy offer (POL-DISC-01 / POL-SUPP-03)",
                    np.where(
                        scored_df["risk_tier"] == "Medium",
                        "Proactive check-in + AutoPay/support nudge",
                        "Maintain standard nurture cadence",
                    ),
                )
                scored_df = scored_df.sort_values("churn_probability_pct", ascending=False).reset_index(drop=True)

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Rows Scored", f"{len(scored_df):,}")
                s2.metric("High Risk", f"{int((scored_df['risk_tier'] == 'High').sum()):,}")
                s3.metric("Medium Risk", f"{int((scored_df['risk_tier'] == 'Medium').sum()):,}")
                s4.metric("Expected Annual Loss", format_currency(float(scored_df["expected_annual_loss"].sum())))

                st.dataframe(scored_df, use_container_width=True, hide_index=True)
                st.download_button(
                    label="⬇️ Download Scored Results (CSV)",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="scored_churn_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Could not parse uploaded CSV: {exc}")


# ===========================================================================
# TAB 3: AI Retention Copilot (AI/ML Engineer Layer)
# ===========================================================================
with tab_copilot:
    st.markdown(
        "Automatically retrieves the most relevant clauses from **3 built-in company retention policy "
        "documents** using TF-IDF cosine similarity, then drafts a personalized outreach email grounded "
        "strictly in those rules."
    )

    # Allow quick customer switching directly inside Tab 3
    ctrl_a, ctrl_b, ctrl_c = st.columns([1.2, 1.0, 0.9])
    with ctrl_a:
        synced_id = st.session_state["active_profile"].get("customer_id", "CUSTOM-PROFILE")
        quick_options = ["Use Active Profile from Tab 2 (" + synced_id + ")"] + df_all["customer_id"].head(200).tolist()
        selected_copilot_choice = st.selectbox("Target Customer", options=quick_options, index=0)
    with ctrl_b:
        tone = st.selectbox(
            "Outreach Tone",
            options=["Empathetic & Consultative", "Executive & Concise", "Direct & Value-Focused"],
            index=0,
        )
    with ctrl_c:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        regen_clicked = st.button("✨ Generate Retention Plan", type="primary", use_container_width=True)

    if selected_copilot_choice.startswith("Use Active Profile"):
        copilot_profile = dict(st.session_state["active_profile"])
    else:
        r = df_all.loc[df_all["customer_id"] == selected_copilot_choice].iloc[0]
        copilot_profile = {
            "customer_id": str(r["customer_id"]),
            "plan_tier": str(r["plan_tier"]),
            "contract_type": str(r["contract_type"]),
            "tenure_months": int(r["tenure_months"]),
            "monthly_charges": float(r["monthly_charges"]),
            "support_tickets": int(r["support_tickets"]),
            "payment_method": str(r["payment_method"]),
            "tech_support": str(r["tech_support"]),
            "online_security": str(r["online_security"]),
        }

    # Score using best model
    best_pipe = ml_bundle["pipelines"][ml_bundle["best_model_name"]]
    c_input_df = pd.DataFrame([{k: copilot_profile[k] for k in MODEL_FEATURES}])
    c_prob = float(best_pipe.predict_proba(c_input_df)[0, 1])
    c_tier = risk_tier_from_prob(c_prob)
    c_clv = estimate_clv(
        copilot_profile["monthly_charges"],
        copilot_profile["tenure_months"],
        copilot_profile["contract_type"],
        c_prob,
    )
    c_drivers = compute_customer_drivers(copilot_profile, ml_bundle, top_k=5)
    retrieved_clauses = retrieve_relevant_policies(copilot_profile, c_drivers, c_prob, top_k=3)

    # Compact context bar
    badge_cls = {"Low": "badge-low", "Medium": "badge-medium", "High": "badge-high"}[c_tier]
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-title">
                Active Account: <code>{copilot_profile['customer_id']}</code> &nbsp;
                <span class="badge {badge_cls}">{c_tier} Risk ({c_prob * 100:.1f}%)</span>
            </div>
            <div class="info-card-body">
                <b>Plan:</b> {copilot_profile['plan_tier']} &nbsp;|&nbsp;
                <b>Contract:</b> {copilot_profile['contract_type']} &nbsp;|&nbsp;
                <b>Tenure:</b> {copilot_profile['tenure_months']} mo &nbsp;|&nbsp;
                <b>MRR:</b> ${copilot_profile['monthly_charges']:.2f} &nbsp;|&nbsp;
                <b>CLV:</b> ${c_clv:,.0f} &nbsp;|&nbsp;
                <b>Tickets:</b> {copilot_profile['support_tickets']} &nbsp;|&nbsp;
                <b>Payment:</b> {copilot_profile['payment_method']} &nbsp;|&nbsp;
                <b>Tech Support:</b> {copilot_profile['tech_support']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Generate automatically on context change or button click so Tab 3 is never empty
    copilot_sig = (
        copilot_profile["customer_id"],
        copilot_profile["contract_type"],
        copilot_profile["tenure_months"],
        round(copilot_profile["monthly_charges"], 2),
        copilot_profile["support_tickets"],
        copilot_profile["payment_method"],
        copilot_profile["tech_support"],
        copilot_profile["online_security"],
        tone,
    )
    if regen_clicked or st.session_state.get("copilot_sig") != copilot_sig:
        with st.spinner("Matching policies & drafting personalized outreach..."):
            plan = generate_retention_plan(
                copilot_profile, c_prob, c_tier, c_clv, c_drivers, retrieved_clauses, tone
            )
            st.session_state["copilot_plan"] = plan
            st.session_state["copilot_sig"] = copilot_sig
    else:
        plan = st.session_state["copilot_plan"]

    if plan.get("notice"):
        st.info(plan["notice"])

    left_rag, right_email = st.columns([0.95, 1.25])
    with left_rag:
        st.markdown("#### Retrieved Policy Snippets (TF-IDF Match)")
        for clause in retrieved_clauses:
            sim_pct = min(99.0, clause["score"] * 100.0)
            st.markdown(
                f"""
                <div class="info-card">
                    <div class="info-card-title">
                        <span class="badge badge-indigo">{clause['clause_id']}</span>
                        &nbsp; {clause['heading']}
                    </div>
                    <div class="info-card-body" style="margin-top:0.35rem;">
                        {clause['text']}
                    </div>
                    <div style="font-size:0.76rem; opacity:0.68; margin-top:0.4rem;">
                        Source: <b>{clause['doc_title']}</b> • TF-IDF cosine score: <b>{sim_pct:.1f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right_email:
        st.markdown("#### Recommended Offer & Personalized Email")
        mode_badge = "badge-low" if "Gemini" in plan["mode"] else "badge-slate"
        st.markdown(
            f"<span class='badge {mode_badge}'>{plan['mode']}</span> &nbsp; "
            f"<span class='badge badge-indigo'>Approval: {plan['approval_level']}</span>",
            unsafe_allow_html=True,
        )
        st.markdown("")
        st.markdown(plan["recommended_offer"])
        area_key = "email_area_" + "_".join(str(x) for x in copilot_sig)
        st.text_area(
            "Customer-Ready Email Draft",
            value=plan["email_draft"],
            height=290,
            key=area_key,
        )
        cites_str = ", ".join(f"`{c}`" for c in plan["citations"])
        st.caption(f"Policy citations used: {cites_str}")
        st.download_button(
            label="⬇️ Download Outreach Draft (.txt)",
            data=plan["email_draft"].encode("utf-8"),
            file_name=f"retention_email_{copilot_profile['customer_id'].lower()}.txt",
            mime="text/plain",
        )

    st.divider()
    st.markdown("#### Browse Built-In Company Retention Policy Library (3 Documents)")
    for doc in POLICY_DOCUMENTS:
        with st.expander(f"📄 {doc['doc_id']} — {doc['title']}"):
            st.caption(doc["summary"])
            for clause in doc["clauses"]:
                st.markdown(f"- **`{clause['clause_id']}` — {clause['heading']}:** {clause['text']}")


# ===========================================================================
# TAB 4: Model Performance & Architecture
# ===========================================================================
with tab_arch:
    st.subheader("Model Benchmark (Held-Out 20% Stratified Test Set)")
    st.caption(
        f"Evaluated on **{ml_bundle['test_size']:,}** unseen customers after training on "
        f"**{ml_bundle['train_size']:,}** customers using a leak-free Scikit-learn `ColumnTransformer` pipeline."
    )

    metrics_df = ml_bundle["metrics_df"].copy()
    metrics_df.insert(
        0,
        "Status",
        ["🏆 Best (Active)" if i == 0 else "Benchmark" for i in range(len(metrics_df))],
    )
    st.dataframe(
        metrics_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
            "Precision": st.column_config.NumberColumn("Precision", format="%.4f"),
            "Recall": st.column_config.NumberColumn("Recall", format="%.4f"),
            "F1 Score": st.column_config.NumberColumn("F1 Score", format="%.4f"),
            "Accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
        },
    )

    p1, p2 = st.columns([1.2, 1.0])
    with p1:
        fig_roc = go.Figure()
        roc_colors = {
            "XGBoost": PALETTE["primary"],
            "Random Forest": PALETTE["teal"],
            "Logistic Regression": PALETTE["amber"],
        }
        for model_name, data in ml_bundle["roc_curves"].items():
            fig_roc.add_trace(
                go.Scatter(
                    x=data["fpr"],
                    y=data["tpr"],
                    mode="lines",
                    name=f"{model_name} (AUC = {data['auc']:.3f})",
                    line=dict(color=roc_colors.get(model_name, PALETTE["sky"]), width=2.8),
                    hovertemplate=f"<b>{model_name}</b><br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline (AUC = 0.500)",
                line=dict(color=PALETTE["slate"], width=1.5, dash="dash"),
            )
        )
        fig_roc.update_layout(
            **base_plotly_layout(height=360),
            title="ROC Curve Comparison",
            xaxis=dict(title="False Positive Rate", range=[0, 1], gridcolor=PALETTE["muted_grid"]),
            yaxis=dict(title="True Positive Rate", range=[0, 1.02], gridcolor=PALETTE["muted_grid"]),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with p2:
        imp_df = ml_bundle["global_importance_df"]
        fig_imp = go.Figure(
            data=[
                go.Bar(
                    x=imp_df["ImportancePct"],
                    y=imp_df["Feature"],
                    orientation="h",
                    marker_color=PALETTE["primary"],
                    text=[f"{v:.1f}%" for v in imp_df["ImportancePct"]],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Relative Importance: %{x:.1f}%<extra></extra>",
                )
            ]
        )
        fig_imp.update_layout(
            **base_plotly_layout(height=360, margin={"l": 16, "r": 28, "t": 44, "b": 16}),
            title="Global Feature Importance (XGBoost)",
            xaxis=dict(
                title="Normalized Gain Share (%)",
                range=[0, max(20, float(imp_df["ImportancePct"].max()) * 1.28)],
                gridcolor=PALETTE["muted_grid"],
            ),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.divider()
    st.subheader("System Architecture Summary")
    a1, a2, a3 = st.columns(3)
    with a1:
        st.markdown(
            """
            <div class="info-card">
                <div class="info-card-title">1. Data Analyst Layer</div>
                <div class="info-card-body">
                    Deterministic 3,000-row Telco/SaaS dataset cached with <code>@st.cache_data</code>
                    and queried live via an in-memory <b>SQLite</b> database supporting CTEs,
                    <code>NTILE(5)</code> RFM scoring, and cumulative revenue-at-risk window functions.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="info-card">
                <div class="info-card-title">2. Data Scientist Layer</div>
                <div class="info-card-body">
                    Leak-free Scikit-learn preprocessing pipeline cached with <code>@st.cache_resource</code>,
                    benchmarking <b>Logistic Regression</b>, <b>Random Forest</b>, and <b>XGBoost</b>.
                    Local customer drivers use exact additive log-odds contributions against the training mean.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a3:
        st.markdown(
            """
            <div class="info-card">
                <div class="info-card-title">3. AI / ML Engineer Layer</div>
                <div class="info-card-body">
                    TF-IDF + cosine similarity retrieves top policy clauses from 3 internal retention
                    documents. Outreach generation calls <b>Gemini 2.5 Flash</b> (REST) when
                    <code>GEMINI_API_KEY</code> is present, or falls back seamlessly to a grounded rule engine.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        ```text
        Synthetic Data (3,000 rows, @st.cache_data)
             ├──▶ In-Memory SQLite (CTEs, Window Functions, RFM) ──▶ Tab 1: KPIs & Plotly Charts
             └──▶ ML Pipeline (@st.cache_resource: LR / RF / XGB) ──▶ Tab 2: Live & Batch Scoring + Drivers
                                                                  └──▶ Tab 4: ROC Curves & Joblib Export
                                                                            │
        Company Policy KB (3 Docs) ──▶ TF-IDF Retriever (Top-3 Clauses) ───┴──▶ Tab 3: Gemini / Fallback Copilot
        ```
        """
    )

    st.download_button(
        label=f"⬇️ Download Best Trained Pipeline ({ml_bundle['best_model_name']}, .joblib)",
        data=ml_bundle["best_model_bytes"],
        file_name=f"churn_model_{ml_bundle['best_model_name'].lower().replace(' ', '_')}.joblib",
        mime="application/octet-stream",
    )
