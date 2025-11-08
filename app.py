
import time
import json
import random
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np
import streamlit as st

st.set_page_config(page_title="FIL Orchestrator MVP",
                   page_icon="💳", layout="wide")

# -----------------------------
# Mock "Financial Interop Layer"
# -----------------------------
COMMON_MODEL_SPEC = {
    "member": {
        "member_id": "string",
        "full_name": "string",
        "email": "string",
        "phone": "string"
    },
    "account": {
        "account_id": "string",
        "member_id": "string",
        "type": "checking|savings|credit",
        "balance": "number",
        "available": "number",
        "currency": "USD"
    },
    "transaction": {
        "txn_id": "string",
        "account_id": "string",
        "posted_at": "ISO8601",
        "amount": "number (neg=debit, pos=credit)",
        "merchant": "string",
        "category": "string"
    },
    "autopay_mandate": {
        "mandate_id": "string",
        "member_id": "string",
        "biller": "string",
        "amount": "number|percent",
        "due_day": "1..31",
        "from_account_id": "string",
        "max_cap": "number",
        "start_date": "ISO8601",
        "status": "active|paused|cancelled",
        "notifications": "email|sms|push"
    }
}

MOCK_MEMBER = {
    "member_id": "M12345",
    "full_name": "Alex Kim",
    "email": "alex.kim@example.com",
    "phone": "+1-206-555-1212",
}

MOCK_ACCOUNTS = [
    {"account_id": "A1001", "member_id": "M12345", "type": "checking",
        "balance": 246.23, "available": 240.23, "currency": "USD"},
    {"account_id": "A2001", "member_id": "M12345", "type": "savings",
        "balance": 1325.50, "available": 1325.50, "currency": "USD"},
]


def mock_transactions(n=50, seed=7):
    random.seed(seed)
    np.random.seed(seed)
    merchants = ["Safeway", "Starbucks", "Shell", "Amazon",
                 "Fred Meyer", "Netflix", "Utility Co", "Employer Inc"]
    cats = ["groceries", "coffee", "gas", "retail",
            "groceries", "subscription", "utilities", "income"]
    txns = []
    for i in range(n):
        acc = random.choice(MOCK_ACCOUNTS)["account_id"]
        m = random.choice(merchants)
        c = cats[merchants.index(m)] if m in merchants else "other"
        amt = round(random.uniform(-120, -3), 2)
        if m == "Employer Inc":
            amt = round(random.uniform(800, 1600), 2)
        ts = pd.Timestamp("2025-10-01") + pd.to_timedelta(i, unit="D")
        txns.append({"txn_id": f"T{i:04d}", "account_id": acc, "posted_at": ts.isoformat(
        ), "amount": float(amt), "merchant": m, "category": c})
    return pd.DataFrame(txns)


MOCK_TXNS = mock_transactions()

CONNECTORS = {
    "Core": {"status": "healthy", "latency_ms": 55},
    "Payments": {"status": "healthy", "latency_ms": 80},
    "CRM": {"status": "healthy", "latency_ms": 40},
    "Fraud": {"status": "degraded", "latency_ms": 180},
    "Coaching": {"status": "healthy", "latency_ms": 60},
    "Privacy": {"status": "healthy", "latency_ms": 50},
}


def connector_health_df():
    rows = []
    for k, v in CONNECTORS.items():
        rows.append(
            {"Connector": k, "Status": v["status"], "Avg Latency (ms)": v["latency_ms"]})
    return pd.DataFrame(rows)


def calc_safe_to_spend(df: pd.DataFrame, balance: float, days_ahead: int = 14, reserve: float = 100.0) -> Tuple[float, Dict]:
    if df.empty:
        return max(balance - reserve, 0.0), {"avg_daily_spend": 0, "expected_income": 0}
    df = df.copy()
    df["date"] = pd.to_datetime(df["posted_at"]).dt.date
    last30 = df[df["date"] >= (pd.to_datetime(
        df["date"]).max() - pd.Timedelta(days=30)).date()]
    daily = last30.groupby("date")["amount"].sum()
    avg_daily_out = -daily.clip(upper=0).mean() if not daily.empty else 0.0
    expected_income = last30[last30["amount"] >
                             0]["amount"].mean() if not last30.empty else 0.0
    spend_forecast = (avg_daily_out if pd.notna(
        avg_daily_out) else 0.0) * days_ahead
    income_forecast = expected_income if (
        pd.notna(expected_income) and expected_income > 0 and days_ahead >= 7) else 0.0
    projected_balance = balance - spend_forecast + income_forecast
    sts = max(projected_balance - reserve, 0.0)
    return float(sts), {"avg_daily_spend": float(avg_daily_out or 0.0), "expected_income": float(income_forecast or 0.0)}


def predict_overdraft(df: pd.DataFrame, balance: float, limit: float = 0.0, horizon_days: int = 7) -> float:
    sts, _ = calc_safe_to_spend(
        df, balance, days_ahead=horizon_days, reserve=0.0)
    projected = sts
    z = -(projected - limit) / 50.0
    prob = 1 / (1 + np.exp(-z))
    return float(np.clip(prob, 0, 1))


def supportive_message(balance: float, safe_to_spend_amt: float) -> str:
    if safe_to_spend_amt <= 0:
        return (
            f"We’re here for you. Your current balance is ${balance:,.2f}. "
            "To help reduce stress, let’s keep spending within a safe range — we can temporarily pause auto‑savings transfers "
            "and set a gentle reminder for your next paycheck. "
            "Would you like a simple plan for this week and a heads‑up if your balance gets close to zero?"
        )
    return (
        f"Good news — it’s safe to spend about ${safe_to_spend_amt:,.0f} over the next few days. "
        "If anything changes, we’ll nudge you calmly. Want tips on saving without feeling restricted?"
    )


def neutral_message(balance: float, safe_to_spend_amt: float) -> str:
    return f"Current balance: ${balance:,.2f}. Safe‑to‑spend: ${safe_to_spend_amt:,.0f}."


def simulate_ctr(tone: str, sends: int = 1000, seed: int = 42) -> Tuple[float, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base = 0.08 if tone == "neutral" else 0.15
    p = rng.normal(loc=base, scale=0.01, size=sends).clip(0.01, 0.9)
    clicks = rng.binomial(1, p)
    df = pd.DataFrame({"send_id": range(sends), "clicked": clicks})
    ctr = df["clicked"].mean()
    return float(ctr), df


def estimate_data_dividend(opt_in: bool, monthly_spend: float) -> float:
    if not opt_in:
        return 0.0
    tier = 0.001 if monthly_spend < 1000 else 0.002
    return float(min(5.0, monthly_spend * tier))


def create_autopay_preview(biller: str, amount: float, due_day: int, from_acct: str, cap: float, start: str) -> Dict:
    return {
        "mandate_id": f"MND{random.randint(1000,9999)}",
        "member_id": MOCK_MEMBER["member_id"],
        "biller": biller,
        "amount": amount,
        "due_day": due_day,
        "from_account_id": from_acct,
        "max_cap": cap,
        "start_date": start,
        "status": "active",
        "notifications": "push"
    }


def timeline_log(step: str, detail: str) -> Dict:
    return {"time": datetime.now().strftime("%H:%M:%S"), "step": step, "detail": detail}


def simulate_step(duration=0.3):
    time.sleep(duration)


def orchestrate_event(event_type: str, payload: Dict, df_txn: pd.DataFrame) -> List[Dict]:
    log = []
    log.append(timeline_log(
        "RECEIVED", f"Event '{event_type}' with payload={payload}"))
    simulate_step()
    log.append(timeline_log(
        "VALIDATE", "Schema validation passed against Common Model."))
    simulate_step()
    log.append(timeline_log(
        "ENRICH", "Fetched member + accounts from Core; pulled comms prefs from CRM."))

    simulate_step()
    route = []
    if event_type == "low_balance":
        route = ["CRM.notify", "Core.create_transfer_offer"]
    elif event_type == "card_lost":
        route = ["Core.freeze_card", "Fraud.monitor", "CRM.notify"]
    elif event_type == "billpay_failure":
        route = ["Payments.retry", "CRM.notify", "Core.set_nsf_flag"]
    elif event_type == "roundup_savings":
        route = ["Core.create_sweep", "CRM.notify"]
    elif event_type == "anxiety_balance":
        route = ["Compute.safe_to_spend",
                 "CRM.notify_supportive", "Coaching.offer_session"]
    elif event_type == "autopay_setup":
        route = ["Core.create_ach_mandate", "Payments.schedule",
                 "CRM.notify", "Privacy.record_consent_if_any"]
    else:
        route = ["CRM.notify"]

    log.append(timeline_log("ROUTE", f"Planned actions: {', '.join(route)}"))

    for action in route:
        simulate_step()
        if action == "Compute.safe_to_spend":
            sts, meta = calc_safe_to_spend(df_txn, payload.get(
                "current_balance", 0.0), days_ahead=10, reserve=100.0)
            log.append(timeline_log(
                "ACTION", f"{action} → ${sts:,.0f} (avg_daily_spend=${meta['avg_daily_spend']:.2f})"))
            continue
        if "Fraud" in action and random.random() < 0.2:
            log.append(timeline_log(
                "ACTION", f"{action} → retrying due to connector lag"))
            simulate_step()
        log.append(timeline_log("ACTION", f"{action} → success"))

    simulate_step()
    log.append(timeline_log(
        "EMIT", "Pushed event + results to analytics topic 'fil.events.v1'"))
    log.append(timeline_log("DONE", f"Event '{event_type}' processed."))
    return log


def health_score(df: pd.DataFrame) -> float:
    if df.empty:
        return 50.0
    income = df[df["amount"] > 0]["amount"].sum()
    spend = -df[df["amount"] < 0]["amount"].sum()
    sub = -df[df["category"] == "subscription"]["amount"].sum()
    volatility = df["amount"].std() if not df.empty else 0.0
    score = 60 + 20 * np.tanh((income - spend) / 2000) - \
        0.01 * volatility - 0.02 * sub
    return float(np.clip(score, 0, 100))


def show_timeline(logs: List[Dict]):
    for item in logs:
        st.write(f"**{item['time']} — {item['step']}**: {item['detail']}")


st.title("💳 Financial Interoperability Layer — Event Orchestrator (MVP)")
st.caption("Demo: unified model, connectors, event orchestration, anxiety‑aware messaging, Autopay, and quick analytics for a credit union.")

st.sidebar.header("🔧 Controls")
persona = st.sidebar.selectbox(
    "Persona", ["Member", "Operations", "Analyst"], index=0)
event = st.sidebar.selectbox(
    "Trigger Event",
    ["low_balance", "card_lost", "billpay_failure",
        "roundup_savings", "anxiety_balance", "autopay_setup"],
    help="Includes 'anxiety_balance' and 'autopay_setup' demo flows"
)
account_choice = st.sidebar.selectbox(
    "Account", [a["account_id"] for a in MOCK_ACCOUNTS])
run_btn = st.sidebar.button("Run Orchestration ▶")

st.sidebar.markdown("---")
st.sidebar.subheader("Upload Transactions (optional)")
uploaded = st.sidebar.file_uploader(
    "CSV with columns: posted_at, amount, merchant, category, account_id", type=["csv"])
if uploaded is not None:
    try:
        user_txns = pd.read_csv(uploaded)
    except Exception:
        user_txns = pd.DataFrame()
else:
    user_txns = pd.DataFrame()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Connectors", len(CONNECTORS))
col2.metric("Healthy", sum(1 for c in CONNECTORS.values()
            if c["status"] == "healthy"))
col3.metric("Degraded", sum(1 for c in CONNECTORS.values()
            if c["status"] == "degraded"))
col4.metric("Demo Accounts", len(MOCK_ACCOUNTS))
col5.metric("New Flows", 3, help="Anxiety‑free summary, A/B tone test, Autopay")

tabs = st.tabs(["📚 Common Model", "🧩 Connectors", "🚦 Orchestrator",
               "🫶 Anxiety Assist", "🧪 A/B Tone Test", "⚙️ Autopay", "📈 Member Insights"])

with tabs[0]:
    st.subheader("Common Data Model (what everything maps to)")
    st.json(COMMON_MODEL_SPEC, expanded=False)
    st.markdown("**Example normalized member**")
    st.json(MOCK_MEMBER, expanded=False)
    st.markdown("**Example normalized accounts**")
    st.dataframe(pd.DataFrame(MOCK_ACCOUNTS), use_container_width=True)

with tabs[1]:
    st.subheader("Connector Health")
    st.dataframe(connector_health_df(), use_container_width=True)
    st.caption(
        "These represent abstractions over vendor systems (Core, Payments, CRM, Fraud, Coaching, Privacy).")

with tabs[2]:
    st.subheader("Event Orchestrator")
    st.markdown(
        "**Flow:** Validate → Enrich → Policy/Route → Execute (retries/idempotency) → Emit → Done")
    df_base = user_txns if not user_txns.empty else MOCK_TXNS.copy()
    current_balance = next(
        a["available"] for a in MOCK_ACCOUNTS if a["account_id"] == account_choice)
    payload = {
        "member": MOCK_MEMBER["member_id"],
        "account": account_choice,
        "threshold": 250.0 if event == "low_balance" else None,
        "current_balance": current_balance,
    }
    st.code(json.dumps(payload, indent=2), language="json")

    if run_btn:
        with st.spinner("Processing event through the FIL..."):
            logs = orchestrate_event(event, payload, df_base)
        st.success("Event processed.")
        show_timeline(logs)
    else:
        st.info("Choose an event and click **Run Orchestration ▶** in the sidebar.")

with tabs[3]:
    st.subheader("Anxiety‑Free Balance Summary")
    df = user_txns if not user_txns.empty else MOCK_TXNS.copy()
    current_balance = next(
        a["available"] for a in MOCK_ACCOUNTS if a["account_id"] == account_choice)
    sts, meta = calc_safe_to_spend(
        df, current_balance, days_ahead=10, reserve=100.0)
    prob_od = predict_overdraft(df, current_balance, limit=0.0, horizon_days=7)

    c1, c2, c3 = st.columns(3)
    c1.metric("Current Balance", f"${current_balance:,.2f}")
    c2.metric("Safe‑to‑Spend (10d)", f"${sts:,.0f}")
    c3.metric("Overdraft Risk (7d)", f"{prob_od*100:.0f}%")

    st.markdown("**Supportive summary (credit‑union tone)**")
    st.info(supportive_message(current_balance, sts))

    with st.expander("See neutral version"):
        st.write(neutral_message(current_balance, sts))

    st.caption(
        f"Assumptions • Avg daily spend: ${meta['avg_daily_spend']:.2f} • Expected income in horizon: ${meta['expected_income']:.2f}")

    st.markdown("#### Timeline Scenario: Member Anxiety Event")
    logs = orchestrate_event(
        "anxiety_balance", {"current_balance": current_balance}, df)
    show_timeline(logs)

with tabs[4]:
    st.subheader("Tone‑Optimized Notifications — Tiny A/B Toggle")
    tone = st.radio("Message tone", ["neutral", "supportive"], horizontal=True, index=1,
                    help="Compare click‑through rate (CTR) between neutral and supportive tones.")
    sends = st.slider("Simulated sends", 200, 5000, 1000, 100)
    if st.button("Run A/B Simulation ▶"):
        ctr, df_ab = simulate_ctr(tone=tone, sends=sends, seed=42)
        st.metric("Estimated CTR", f"{ctr*100:.1f}%")
        daily = df_ab.assign(
            day=lambda d: d['send_id'] // max(1, sends//10)).groupby('day')['clicked'].mean()
        st.bar_chart(daily)
    st.caption(
        "Heuristic only for demo purposes — in real life, run randomized experiments on real cohorts.")

with tabs[5]:
    st.subheader("Autopay (with optional Data Dividend)")
    st.caption(
        "Demo only. Real use requires explicit, revocable consent and robust privacy controls.")

    df = user_txns if not user_txns.empty else MOCK_TXNS.copy()
    monthly_spend = float(-df[df["amount"] < 0]["amount"].sum())

    biller = st.selectbox(
        "Biller", ["Utility Co", "Landlord", "Internet", "Phone Carrier", "Credit Card"])
    amount = st.number_input(
        "Fixed amount ($)", min_value=1.0, value=85.00, step=1.0)
    due_day = st.slider("Monthly due day", 1, 28, 12)
    from_acct = st.selectbox("Pay from account", [
                             a["account_id"] for a in MOCK_ACCOUNTS])
    cap = st.number_input("Max cap per month ($)",
                          min_value=10.0, value=150.0, step=5.0)
    start_date = st.date_input("Start date", value=pd.Timestamp.today().date())

    st.markdown("**Member options**")
    notif = st.multiselect(
        "Notifications", ["push", "email", "sms"], default=["push"])
    opt_in = st.checkbox("Opt‑in to anonymized, aggregate insights (Data Dividend)", value=False,
                         help="If opted‑in, member may receive small monthly cashback funded by business insights.")

    est_cashback = estimate_data_dividend(opt_in, monthly_spend)
    st.metric("Estimated monthly cashback", f"${est_cashback:,.2f}")

    if st.button("Preview Mandate & Orchestrate ▶"):
        mandate = create_autopay_preview(
            biller, amount, due_day, from_acct, cap, str(start_date))
        st.code(json.dumps(mandate, indent=2), language="json")
        payload = {"autopay": mandate, "opt_in_data_dividend": opt_in}
        with st.spinner("Creating mandate and scheduling payments..."):
            logs = orchestrate_event("autopay_setup", payload, df)
        st.success("Autopay setup simulated.")
        show_timeline(logs)

with tabs[6]:
    st.subheader("Member Insights & Financial Health")
    df = user_txns if not user_txns.empty else MOCK_TXNS.copy()
    st.caption("Upload your CSV in the sidebar to override demo data.")
    st.dataframe(df.tail(15), use_container_width=True)

    score = health_score(df)
    m1, m2, m3 = st.columns(3)
    income = df[df["amount"] > 0]["amount"].sum()
    spend = -df[df["amount"] < 0]["amount"].sum()
    m1.metric("Health Score", f"{score:.0f}/100")
    m2.metric("30‑day Income", f"${income:,.2f}")
    m3.metric("30‑day Spend", f"${spend:,.2f}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["posted_at"]).dt.date
    daily = df.groupby("date")["amount"].sum().reset_index()
    daily["net_outflow"] = -daily["amount"].clip(upper=0)

    st.line_chart(daily.set_index("date")["amount"])
    st.bar_chart(daily.set_index("date")["net_outflow"])

    st.markdown(
        "**Takeaway:** one normalized model powers analytics, anxiety‑aware messaging, **Autopay**, and orchestration.")
