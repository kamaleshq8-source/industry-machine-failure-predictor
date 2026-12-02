"""Streamlit dashboard for the Industry Machine Failure Predictor demo."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_generator import (
    FEATURE_COLUMNS,
    generate_sample_readings,
    generate_sensor_history,
)

st.set_page_config(
    page_title="Industry Machine Failure Predictor",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

STATUS_COLORS = {"Normal": "#22c55e", "Warning": "#f59e0b", "Critical": "#ef4444"}
STATUS_COPY = {
    "Normal": "Operating within expected conditions.",
    "Warning": "Inspection recommended soon.",
    "Critical": "Immediate maintenance attention recommended.",
}
REMINDER_DB_PATH = Path(__file__).resolve().parent / "maintenance_reminders.sqlite3"
REMINDER_WINDOW_DAYS = 7


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #07111f; color: #e6edf7; }
        [data-testid="stSidebar"] { background: #0b1728; border-right: 1px solid #1d2c40; }
        [data-testid="stHeader"] { background: rgba(7,17,31,.94); }
        .hero { padding: 1.35rem 1.6rem; border: 1px solid #1d3552; border-radius: 16px;
                background: linear-gradient(120deg,#10243b,#0c1728); margin-bottom: 1rem; }
        .hero h1 { margin: 0; color: #f3f7fd; font-size: 2rem; }
        .hero p { color: #9fb0c6; margin: .45rem 0 0; }
        .metric-card { background:#0d1b2c; border:1px solid #20344c; border-radius:14px;
                       padding:1rem 1.1rem; min-height:112px; }
        .metric-label { color:#91a4bb; font-size:.86rem; }
        .metric-value { color:#f4f8ff; font-size:1.75rem; font-weight:700; margin-top:.4rem; }
        .section-note { color:#9fb0c6; font-size:.92rem; }
        .status-pill { display:inline-block; padding:.35rem .7rem; border-radius:99px;
                       font-weight:700; background:#14263b; }
        div[data-testid="stForm"] { background:#0d1b2c; border:1px solid #20344c;
                                     padding:1rem; border-radius:14px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_model():
    try:
        from prediction import load_model

        return load_model()
    except ImportError as error:
        st.error("The machine-learning dependencies could not be loaded.")
        st.code(str(error))
        st.info(
            "Use an administrator-approved Python environment. If Windows reports "
            "that an Application Control policy blocked a SciPy DLL, ask your "
            "administrator to review the package; do not disable the policy."
        )
        st.stop()
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"The demo model could not be prepared: {error}")
        st.info("In a terminal, run: `python train_model.py`")
        st.stop()


def predict_machine(reading: dict[str, float], model) -> dict[str, object]:
    from prediction import predict_machine as predict

    return predict(reading, model)


def status_for_reading(reading: dict[str, float], model) -> dict[str, object]:
    return predict_machine(reading, model)


def create_fleet(model) -> pd.DataFrame:
    fleet = generate_sample_readings(12)
    predictions = [
        status_for_reading(
            {column: float(row[column]) for column in FEATURE_COLUMNS}, model
        )
        for _, row in fleet.iterrows()
    ]
    fleet["status"] = [result["status"] for result in predictions]
    fleet["risk_percent"] = [result["risk_percent"] for result in predictions]
    return fleet


def initialize_state(model) -> None:
    if "fleet" not in st.session_state:
        st.session_state.fleet = create_fleet(model)
        first = st.session_state.fleet.iloc[0]
        st.session_state.reading = {
            column: float(first[column]) for column in FEATURE_COLUMNS
        }
        st.session_state.last_result = status_for_reading(
            st.session_state.reading, model
        )
        st.session_state.selected_machine = str(first["machine_id"])
    if "history_seed" not in st.session_state:
        st.session_state.history_seed = 10


def metric_card(label: str, value: str, accent: str = "#e6edf7") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="color:{accent}">{value}</div></div>',
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>⚙️ Industry Machine Failure Predictor</h1>
          <p>Industrial condition monitoring · Team <b>CYBERNOVA</b> · CMS TechSpark 2026</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.warning(
        "Demonstration only: readings and model training data are synthetic. "
        "No live sensors are connected; reliable real-world predictions require "
        "representative, validated industrial data."
    )


def render_dashboard(model) -> None:
    fleet = st.session_state.fleet
    counts = fleet["status"].value_counts()
    overall = (
        "Critical"
        if counts.get("Critical", 0)
        else "Warning"
        if counts.get("Warning", 0)
        else "Normal"
    )
    st.subheader("Fleet overview")
    cards = st.columns(5)
    metrics = [
        ("Machines monitored", str(len(fleet)), "#f4f8ff"),
        ("Normal", str(counts.get("Normal", 0)), STATUS_COLORS["Normal"]),
        ("Warning", str(counts.get("Warning", 0)), STATUS_COLORS["Warning"]),
        ("Critical", str(counts.get("Critical", 0)), STATUS_COLORS["Critical"]),
        ("Overall health", overall, STATUS_COLORS[overall]),
    ]
    for column, (label, value, color) in zip(cards, metrics):
        with column:
            metric_card(label, value, color)

    st.write("")
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("#### Machine health monitoring")
        chart = px.bar(
            fleet,
            x="machine_id",
            y="risk_percent",
            color="status",
            color_discrete_map=STATUS_COLORS,
            labels={"machine_id": "Machine", "risk_percent": "Estimated failure risk (%)"},
            hover_data=["temperature", "vibration", "pressure", "runtime"],
        )
        chart.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=330,
            margin=dict(l=10, r=10, t=15, b=10),
            legend_title_text="Predicted status",
        )
        st.plotly_chart(chart, use_container_width=True)
    with right:
        st.markdown("#### Current machine")
        machine_ids = fleet["machine_id"].tolist()
        selected = st.selectbox(
            "Select a machine",
            machine_ids,
            index=machine_ids.index(st.session_state.selected_machine)
            if st.session_state.selected_machine in machine_ids
            else 0,
        )
        st.session_state.selected_machine = selected
        selected_row = fleet.loc[fleet["machine_id"] == selected].iloc[0]
        status = str(selected_row["status"])
        st.markdown(
            f'<p class="status-pill" style="color:{STATUS_COLORS[status]}">'
            f'{status} · {STATUS_COPY[status]}</p>',
            unsafe_allow_html=True,
        )
        st.metric("Estimated failure risk", f"{selected_row['risk_percent']:.1f}%")
        cols = st.columns(2)
        cols[0].metric("Temperature", f"{selected_row['temperature']:.1f} °C")
        cols[1].metric("Vibration", f"{selected_row['vibration']:.2f}")
        cols[0].metric("Pressure", f"{selected_row['pressure']:.2f}")
        cols[1].metric("Running time", f"{selected_row['runtime']:.0f} h")

    st.markdown("#### Sensor trends")
    chosen_row = fleet.loc[fleet["machine_id"] == st.session_state.selected_machine].iloc[0]
    trend = generate_sensor_history(
        {column: float(chosen_row[column]) for column in FEATURE_COLUMNS},
        random_state=st.session_state.history_seed,
    )
    trend_cols = st.columns(3)
    labels = [
        ("temperature", "Temperature trend (°C)", "#38bdf8"),
        ("vibration", "Vibration trend", "#a78bfa"),
        ("pressure", "Pressure trend", "#34d399"),
    ]
    for column, (key, title, color) in zip(trend_cols, labels):
        with column:
            fig = px.line(trend, x="time", y=key, title=title, markers=True)
            fig.update_traces(line_color=color, marker_size=5)
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=260,
                margin=dict(l=10, r=10, t=45, b=10),
                xaxis_title=None,
                yaxis_title=None,
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Failure risk gauge")
    risk = float(
        fleet.loc[
            fleet["machine_id"] == st.session_state.selected_machine, "risk_percent"
        ].iloc[0]
    )
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk,
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": STATUS_COLORS.get(status, "#38bdf8")},
                "steps": [
                    {"range": [0, 35], "color": "#153124"},
                    {"range": [35, 70], "color": "#3a2d16"},
                    {"range": [70, 100], "color": "#3b1e27"},
                ],
            },
            title={"text": f"{st.session_state.selected_machine} · model-estimated risk"},
        )
    )
    gauge.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(l=20, r=20, t=55, b=15),
    )
    st.plotly_chart(gauge, use_container_width=True)
    render_maintenance_reminders(fleet)


def initialize_reminder_database() -> None:
    """Create the local persistent reminder store when it is first needed."""
    with closing(sqlite3.connect(REMINDER_DB_PATH)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS maintenance_reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    machine_id TEXT NOT NULL,
                    last_service_date TEXT NOT NULL,
                    next_service_date TEXT NOT NULL
                )
                """
            )


def load_maintenance_reminders() -> list[sqlite3.Row]:
    with closing(sqlite3.connect(REMINDER_DB_PATH)) as connection:
        connection.row_factory = sqlite3.Row
        return connection.execute(
            """
            SELECT id, machine_id, last_service_date, next_service_date
            FROM maintenance_reminders
            ORDER BY next_service_date, machine_id
            """
        ).fetchall()


def save_maintenance_reminder(
    machine_id: str, last_service_date: date, next_service_date: date
) -> None:
    with closing(sqlite3.connect(REMINDER_DB_PATH)) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO maintenance_reminders
                    (machine_id, last_service_date, next_service_date)
                VALUES (?, ?, ?)
                """,
                (
                    machine_id,
                    last_service_date.isoformat(),
                    next_service_date.isoformat(),
                ),
            )


def update_maintenance_reminder(
    reminder_id: int,
    machine_id: str,
    last_service_date: date,
    next_service_date: date,
) -> None:
    with closing(sqlite3.connect(REMINDER_DB_PATH)) as connection:
        with connection:
            connection.execute(
                """
                UPDATE maintenance_reminders
                SET machine_id = ?, last_service_date = ?, next_service_date = ?
                WHERE id = ?
                """,
                (
                    machine_id,
                    last_service_date.isoformat(),
                    next_service_date.isoformat(),
                    reminder_id,
                ),
            )


def delete_maintenance_reminder(reminder_id: int) -> None:
    with closing(sqlite3.connect(REMINDER_DB_PATH)) as connection:
        with connection:
            connection.execute(
                "DELETE FROM maintenance_reminders WHERE id = ?", (reminder_id,)
            )


def days_until_service(next_service_date: str) -> int:
    return (date.fromisoformat(next_service_date) - date.today()).days


def render_maintenance_reminders(fleet: pd.DataFrame) -> None:
    st.divider()
    st.subheader("Maintenance Reminder")
    st.markdown(
        '<p class="section-note">Track planned service dates for machines in the '
        'current fleet. Reminders are saved locally and remain after app restarts.</p>',
        unsafe_allow_html=True,
    )
    try:
        initialize_reminder_database()
        reminders = load_maintenance_reminders()
    except sqlite3.Error as error:
        st.error(f"Could not access the maintenance reminder database: {error}")
        return

    machine_ids = fleet["machine_id"].astype(str).tolist()
    with st.expander("Add a maintenance reminder", expanded=not reminders):
        with st.form("add_maintenance_reminder"):
            machine_id = st.selectbox("Machine", machine_ids, key="new_reminder_machine")
            last_service = st.date_input(
                "Last service date",
                value=date.today(),
                key="new_reminder_last_service",
            )
            next_service = st.date_input(
                "Next service date",
                value=date.today() + timedelta(days=30),
                key="new_reminder_next_service",
            )
            submitted = st.form_submit_button("Save reminder", type="primary")

        if submitted:
            if next_service <= last_service:
                st.error("The next service date must be after the last service date.")
            else:
                try:
                    save_maintenance_reminder(machine_id, last_service, next_service)
                    st.success("Maintenance reminder saved.")
                    st.rerun()
                except sqlite3.Error as error:
                    st.error(f"Could not save this maintenance reminder: {error}")

    if not reminders:
        st.info("No maintenance reminders yet. Add one above to get started.")
        return

    st.markdown("#### Upcoming and overdue service")
    for reminder in reminders:
        remaining = days_until_service(reminder["next_service_date"])
        if remaining < 0:
            st.error(
                f"**{reminder['machine_id']} — OVERDUE** · "
                f"Next service was {abs(remaining)} day(s) ago "
                f"({reminder['next_service_date']})."
            )
        elif remaining <= REMINDER_WINDOW_DAYS:
            st.warning(
                f"**{reminder['machine_id']} — Maintenance approaching** · "
                f"{remaining} day(s) remaining "
                f"(next service: {reminder['next_service_date']})."
            )

        st.markdown(
            f"- **Machine:** {reminder['machine_id']} · "
            f"**Last service:** {reminder['last_service_date']} · "
            f"**Next service:** {reminder['next_service_date']} · "
            f"**Days remaining:** {remaining}"
        )

    reminder_options = {
        f"{item['machine_id']} · next service {item['next_service_date']} "
        f"(#{item['id']})": item
        for item in reminders
    }
    selected_label = st.selectbox(
        "Choose a reminder to edit or delete",
        list(reminder_options),
        key="selected_reminder",
    )
    selected_reminder = reminder_options[selected_label]
    with st.form("edit_maintenance_reminder"):
        edit_machine = st.selectbox(
            "Machine",
            machine_ids,
            index=(
                machine_ids.index(selected_reminder["machine_id"])
                if selected_reminder["machine_id"] in machine_ids
                else 0
            ),
            key="edit_reminder_machine",
        )
        edit_last_service = st.date_input(
            "Last service date",
            value=date.fromisoformat(selected_reminder["last_service_date"]),
            key=f"edit_last_service_{selected_reminder['id']}",
        )
        edit_next_service = st.date_input(
            "Next service date",
            value=date.fromisoformat(selected_reminder["next_service_date"]),
            key=f"edit_next_service_{selected_reminder['id']}",
        )
        edit_col, delete_col = st.columns(2)
        with edit_col:
            update_submitted = st.form_submit_button("Update reminder")
        with delete_col:
            delete_submitted = st.form_submit_button("Delete reminder")

    if update_submitted:
        if edit_next_service <= edit_last_service:
            st.error("The next service date must be after the last service date.")
        else:
            try:
                update_maintenance_reminder(
                    int(selected_reminder["id"]),
                    edit_machine,
                    edit_last_service,
                    edit_next_service,
                )
                st.success("Maintenance reminder updated.")
                st.rerun()
            except sqlite3.Error as error:
                st.error(f"Could not update this maintenance reminder: {error}")
    if delete_submitted:
        try:
            delete_maintenance_reminder(int(selected_reminder["id"]))
            st.success("Maintenance reminder deleted.")
            st.rerun()
        except sqlite3.Error as error:
            st.error(f"Could not delete this maintenance reminder: {error}")


def render_prediction_page(model) -> None:
    st.subheader("Machine sensor input")
    st.markdown(
        '<p class="section-note">Adjust the controls or type a value into a slider '
        'to enter a machine reading.</p>',
        unsafe_allow_html=True,
    )
    with st.form("sensor_input"):
        col1, col2 = st.columns(2)
        with col1:
            temperature = st.slider(
                "Temperature (°C)", 0.0, 150.0,
                float(st.session_state.reading["temperature"]), step=0.5
            )
            vibration = st.slider(
                "Vibration level", 0.0, 20.0,
                float(st.session_state.reading["vibration"]), step=0.1
            )
        with col2:
            pressure = st.slider(
                "Pressure (bar)", 0.0, 20.0,
                float(st.session_state.reading["pressure"]), step=0.1
            )
            runtime = st.slider(
                "Running time (hours)", 0.0, 20000.0,
                float(st.session_state.reading["runtime"]), step=100.0
            )
        submitted = st.form_submit_button("Predict machine status", type="primary")

    if submitted:
        try:
            st.session_state.reading = {
                "temperature": temperature,
                "vibration": vibration,
                "pressure": pressure,
                "runtime": runtime,
            }
            st.session_state.last_result = predict_machine(
                st.session_state.reading, model
            )
            st.session_state.history_seed += 1
        except (TypeError, ValueError, RuntimeError) as error:
            st.error(f"Could not evaluate these readings: {error}")

    result = st.session_state.last_result
    status = str(result["status"])
    output_cols = st.columns([1, 1, 1])
    with output_cols[0]:
        metric_card("Predicted machine status", status, STATUS_COLORS[status])
    with output_cols[1]:
        metric_card("Estimated failure risk", f"{result['risk_percent']:.1f}%")
    with output_cols[2]:
        metric_card("Model confidence", f"{result['confidence_percent']:.1f}%")
    st.markdown(
        f'<div class="metric-card" style="margin-top:1rem">'
        f'<div class="metric-label">Maintenance recommendation</div>'
        f'<div class="metric-value" style="font-size:1.1rem">{result["recommendation"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Risk is the model's combined predicted probability for Warning or Critical; "
        "confidence is the probability assigned to its selected class. These values "
        "are not calibrated operational guarantees."
    )
    render_single_machine_charts(st.session_state.reading, result, st.session_state.history_seed)


def render_single_machine_charts(
    reading: dict[str, float], result: dict[str, object], random_state: int
) -> None:
    st.markdown("#### Reading trends and estimated risk")
    history = generate_sensor_history(reading, random_state=random_state)
    columns = st.columns(3)
    for column, key, title in zip(
        columns,
        ["temperature", "vibration", "pressure"],
        ["Temperature trend", "Vibration trend", "Pressure trend"],
    ):
        with column:
            fig = px.line(history, x="time", y=key, title=title, markers=True)
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=250,
                margin=dict(l=10, r=10, t=45, b=10),
                xaxis_title=None,
                yaxis_title=None,
            )
            st.plotly_chart(fig, use_container_width=True)
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(result["risk_percent"]),
            number={"suffix": "%"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": STATUS_COLORS[str(result["status"])]}},
            title={"text": "Estimated failure risk"},
        )
    )
    gauge.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=270)
    st.plotly_chart(gauge, use_container_width=True)


def render_about() -> None:
    st.subheader("About this demonstration")
    st.write(
        "This hackathon prototype uses a Random Forest classifier trained on "
        "rule-labeled synthetic readings. It demonstrates a workflow and is not "
        "validated for operational decisions."
    )
    st.info(
        "Generated data is for demonstration only. Real industrial sensor data, "
        "domain review, model validation, and deployment-specific safety controls "
        "are required before considering real-world use. No live sensors or paid APIs "
        "are connected."
    )
    st.markdown("**Risk labels**")
    st.markdown(
        "- **Normal:** Machine is operating within expected conditions.\n"
        "- **Warning:** Machine requires inspection soon.\n"
        "- **Critical:** Machine requires immediate maintenance attention."
    )
    st.markdown(
        "**Model evaluation:** Run `python train_model.py` in the project folder "
        "to train and print accuracy, macro precision, macro recall, and the confusion "
        "matrix on a held-out synthetic test split. These results are not real-world "
        "performance claims."
    )


def main() -> None:
    inject_styles()
    model = get_model()
    initialize_state(model)
    render_header()

    with st.sidebar:
        st.markdown("### ⚙️ CYBERNOVA")
        st.caption("CMS TechSpark 2026")
        page = st.radio(
            "Navigation", ["Dashboard", "Predict a machine", "About & model"]
        )
        st.divider()
        st.markdown("#### Demo controls")
        if st.button("Generate Sample Machine Data", use_container_width=True):
            st.session_state.fleet = create_fleet(model)
            selected = st.session_state.fleet.iloc[0]
            st.session_state.reading = {
                column: float(selected[column]) for column in FEATURE_COLUMNS
            }
            st.session_state.last_result = predict_machine(
                st.session_state.reading, model
            )
            st.session_state.selected_machine = str(selected["machine_id"])
            st.session_state.history_seed += 1
            st.rerun()
        if st.button("Reset Dashboard", use_container_width=True):
            for key in ("fleet", "reading", "last_result", "selected_machine"):
                st.session_state.pop(key, None)
            st.session_state.history_seed = 10
            st.rerun()
        st.caption("Synthetic sample readings · no live sensor connection")

    if page == "Dashboard":
        render_dashboard(model)
    elif page == "Predict a machine":
        render_prediction_page(model)
    else:
        render_about()

    st.divider()
    st.caption(
        "Industry Machine Failure Predictor · CYBERNOVA · CMS TechSpark 2026 · "
        "Demonstration prototype, not an industrial safety system."
    )


if __name__ == "__main__":
    main()
