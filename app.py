"""
app.py
Streamlit dashboard for the Face Anti-Spoofing system.

Run from the project root:
    streamlit run app.py

Pages: Home dashboard | Live Camera | Image Test | History | Model Performance
"""

from __future__ import annotations

# IMPORTANT (Windows): MediaPipe must be imported BEFORE pandas/pyarrow, otherwise its DLL fails to initialise
# ("DLL load failed while importing _framework_bindings"). Keep this import first; a test guards the order.
import detection.face_detection  # noqa: F401  (preloads MediaPipe)

import json
import time
import uuid
from datetime import datetime
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # no GUI backend: figures are rendered into the page
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from config import settings
from database.database import DatabaseError, DetectionDatabase
from detection.anti_spoofing import AntiSpoofingDetector, Prediction, decode_image_bytes, draw_prediction
from detection.camera import CameraStream

PAGES = ["Home", "Live Camera", "Image Test", "History", "Model Performance"]
GREEN, RED, GREY = "#16a34a", "#dc2626", "#64748b"

CUSTOM_CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.metric-card {background:#ffffff; border:1px solid #e5e7eb; border-radius:14px; padding:18px 20px;
              box-shadow:0 1px 3px rgba(15,23,42,0.08);}
.metric-card .label {font-size:0.85rem; color:#64748b; margin-bottom:4px;}
.metric-card .value {font-size:2rem; font-weight:700; color:#0f172a;}
.result-card {border-radius:16px; padding:26px 22px; text-align:center; color:#ffffff;}
.result-card .title {font-size:2.6rem; font-weight:800; letter-spacing:1px;}
.result-card .sub {font-size:1rem; opacity:0.95; margin-top:6px;}
.result-real {background:#16a34a;} .result-spoof {background:#dc2626;} .result-idle {background:#64748b;}
</style>
"""


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def metric_card(label: str, value: str, color: Optional[str] = None) -> str:
    style = f' style="color:{color}"' if color else ""
    return f'<div class="metric-card"><div class="label">{label}</div><div class="value"{style}>{value}</div></div>'


def result_card_html(prediction: Optional[Prediction]) -> str:
    """Big REAL / SPOOF banner (or a grey status banner when there is no decision)."""
    if prediction is None or prediction.label is None:
        message = prediction.message if prediction is not None and prediction.message else "Waiting..."
        return f'<div class="result-card result-idle"><div class="title">-</div><div class="sub">{message}</div></div>'
    css = "result-real" if prediction.label == "REAL" else "result-spoof"
    return (f'<div class="result-card {css}"><div class="title">{prediction.label}</div>'
            f'<div class="sub">Confidence {prediction.confidence * 100:.1f}% &nbsp;|&nbsp; '
            f'P(real) {prediction.p_real:.3f}</div></div>')


def to_local_time(timestamp: str) -> str:
    """UTC ISO timestamp -> local 'YYYY-MM-DD HH:MM:SS'."""
    try:
        return datetime.fromisoformat(timestamp).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return timestamp


def history_dataframe(rows: List[Dict]) -> pd.DataFrame:
    """Rows from the database -> a tidy table for display and CSV export."""
    columns = ["Time", "Result", "Confidence (%)", "P(real)", "Source", "Session"]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame({
        "Time": [to_local_time(row["timestamp"]) for row in rows],
        "Result": [row["label"] for row in rows],
        "Confidence (%)": [round(row["confidence"] * 100, 1) for row in rows],
        "P(real)": [round(row["p_real"], 3) for row in rows],
        "Source": [row["source"] for row in rows],
        "Session": [row["session_id"] for row in rows],
    })


def percent(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


@st.cache_resource
def get_database() -> DetectionDatabase:
    return DetectionDatabase()


def model_available() -> bool:
    return settings.MODEL_PATH.is_file()


def require_model() -> bool:
    """Show a clear message and return False if no trained model exists."""
    if model_available():
        return True
    st.error("No trained model found. Train one first with `python -m training.train` "
             "(see the README for the full workflow).")
    return False


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_home(db: DetectionDatabase) -> None:
    st.title(f"{settings.APP_ICON} {settings.APP_TITLE}")
    st.caption("Is the face in front of the camera a live person, or a photo, screen or video?")

    counts = db.get_counts()
    total = counts["TOTAL"]
    spoof_rate = counts["SPOOF"] / total if total else None
    columns = st.columns(4)
    cards = [("Total detections", str(total), None), ("Real faces", str(counts["REAL"]), GREEN),
             ("Spoof attempts", str(counts["SPOOF"]), RED), ("Spoof rate", percent(spoof_rate), None)]
    for column, (label, value, color) in zip(columns, cards):
        column.markdown(metric_card(label, value, color), unsafe_allow_html=True)

    st.write("")
    left, right = st.columns(2)
    with left:
        st.subheader("Real vs spoof")
        if total:
            figure, axis = plt.subplots(figsize=(3.6, 3.6))
            axis.pie([counts["REAL"], counts["SPOOF"]], labels=["REAL", "SPOOF"], colors=[GREEN, RED],
                     startangle=90, wedgeprops={"width": 0.42},
                     autopct=lambda value: f"{value:.0f}%" if value > 0 else "")
            figure.patch.set_alpha(0)
            st.pyplot(figure, use_container_width=False)
            plt.close(figure)
        else:
            st.info("No detections yet. Open **Live Camera** or **Image Test** to create some.")
    with right:
        st.subheader("Activity (last 24 hours with data)")
        activity = db.get_activity("hour", 24)
        if activity:
            table = pd.DataFrame(activity).pivot_table(index="bucket", columns="label", values="count",
                                                       aggfunc="sum", fill_value=0)
            for label in ("REAL", "SPOOF"):
                if label not in table.columns:
                    table[label] = 0
            st.bar_chart(table[["REAL", "SPOOF"]], color=[GREEN, RED])
        else:
            st.info("The activity chart appears after the first detection.")

    confidence = db.get_confidence_stats()
    if confidence:
        st.subheader("Average confidence")
        stat_columns = st.columns(len(confidence))
        for column, (label, stats) in zip(stat_columns, sorted(confidence.items())):
            column.metric(f"{label} ({stats['count']} detections)", percent(stats["average"]),
                          help=f"Lowest confidence seen: {percent(stats['minimum'])}")

    st.subheader("Latest detections")
    latest = history_dataframe(db.get_recent(10))
    if latest.empty:
        st.caption("Nothing recorded yet.")
    else:
        st.dataframe(latest, use_container_width=True, hide_index=True)


def render_session_stats(slot, counts: Dict[str, int]) -> None:
    slot.markdown(
        f"**This session** &nbsp; REAL: **{counts['REAL']}** &nbsp;|&nbsp; SPOOF: **{counts['SPOOF']}** "
        f"&nbsp;|&nbsp; Total: **{counts['TOTAL']}**"
    )


def run_live_loop(db: DetectionDatabase, frame_slot, result_slot, stats_slot) -> None:
    """Read the webcam, classify each frame and update the page until the user presses Stop
    (Streamlit interrupts this loop on the next click). The camera is always released."""
    session_id = st.session_state.get("session_id", "default")
    last_logged = 0.0
    render_session_stats(stats_slot, db.get_counts(session_id))
    try:
        with CameraStream() as camera, AntiSpoofingDetector() as detector:
            while True:
                frame = camera.read()
                if frame is None:
                    time.sleep(0.01)
                    continue

                prediction = detector.analyze(frame)
                frame_slot.image(draw_prediction(frame, prediction), channels="BGR", use_column_width=True)
                result_slot.markdown(result_card_html(prediction), unsafe_allow_html=True)

                now = time.time()
                if prediction.label is not None and now - last_logged >= settings.DB_LOG_INTERVAL_SEC:
                    db.add_detection(prediction.label, prediction.p_real, prediction.confidence,
                                     source="streamlit", session_id=session_id)
                    last_logged = now
                    render_session_stats(stats_slot, db.get_counts(session_id))
                time.sleep(0.005)
    except (FileNotFoundError, RuntimeError, ValueError) as error:  # camera, model or database problems
        st.session_state.camera_on = False
        st.error(f"Live detection stopped: {error}")


def page_live(db: DetectionDatabase) -> None:
    st.title("Live Camera Detection")
    if not require_model():
        return

    st.write("Click **Start camera**. The largest face in view is classified as REAL or SPOOF "
             "and each result is saved to the history.")
    start_column, stop_column, _ = st.columns([1, 1, 3])
    if start_column.button("Start camera", type="primary", use_container_width=True):
        st.session_state.camera_on = True
        st.session_state.session_id = uuid.uuid4().hex[:8]
    if stop_column.button("Stop camera", use_container_width=True):
        st.session_state.camera_on = False

    video_column, info_column = st.columns([3, 2])
    with video_column:
        frame_slot = st.empty()
    with info_column:
        result_slot = st.empty()
        stats_slot = st.empty()

    result_slot.markdown(result_card_html(None), unsafe_allow_html=True)
    if not st.session_state.get("camera_on", False):
        frame_slot.info("The camera is off.")
        return
    run_live_loop(db, frame_slot, result_slot, stats_slot)


def page_image_test(db: DetectionDatabase) -> None:
    st.title("Image Test")
    st.write("Upload a photo of a face to classify it (no webcam needed). Try a selfie and a photo of a screen.")
    if not require_model():
        return

    upload = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp"])
    if upload is None:
        return

    try:
        image = decode_image_bytes(upload.getvalue())
    except ValueError as error:
        st.error(str(error))
        return

    try:
        with AntiSpoofingDetector() as detector:
            prediction = detector.analyze(image, smooth=False)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        st.error(f"Could not analyse the image: {error}")
        return

    image_column, result_column = st.columns([3, 2])
    image_column.image(draw_prediction(image, prediction), channels="BGR", use_column_width=True)
    result_column.markdown(result_card_html(prediction), unsafe_allow_html=True)

    if prediction.label is not None:
        if result_column.button("Save result to history"):
            db.add_detection(prediction.label, prediction.p_real, prediction.confidence, source="upload",
                             session_id="uploads")
            result_column.success("Saved.")


def page_history(db: DetectionDatabase) -> None:
    st.title("Detection History")
    filter_column, limit_column = st.columns(2)
    choice = filter_column.selectbox("Result", ["All", "REAL", "SPOOF"])
    limit = limit_column.slider("Rows to show", 10, 1000, settings.HISTORY_DISPLAY_LIMIT, step=10)

    table = history_dataframe(db.get_recent(limit, None if choice == "All" else choice))
    if table.empty:
        st.info("No detections match yet.")
    else:
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.download_button("Download as CSV", table.to_csv(index=False).encode("utf-8"),
                           file_name="detection_history.csv", mime="text/csv")

    st.divider()
    st.subheader("Clear history")
    confirmed = st.checkbox("I understand this permanently deletes all saved detections.")
    if st.button("Delete all detections", disabled=not confirmed):
        removed = db.clear_history()
        st.success(f"Deleted {removed} detection(s).")
        st.rerun()


def page_performance() -> None:
    st.title("Model Performance")
    report_path = settings.REPORTS_DIR / "evaluation_report.json"
    if not report_path.is_file():
        st.info("No evaluation yet. Train the model with `python -m training.train`; "
                "the results appear here afterwards.")
        return
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        test = report["results"]["test"]["default_threshold"]
    except (OSError, ValueError, KeyError) as error:
        st.error(f"The evaluation report could not be read: {error}")
        return

    for message in report.get("warnings", []):
        st.warning(message)

    st.caption(f"Held-out test set: {test['samples']} images | decision threshold {test['threshold']:.2f} | "
               f"best epoch {report.get('best_epoch')} of {report.get('epochs_run')}")
    first = st.columns(4)
    first[0].metric("Accuracy", percent(test["accuracy"]))
    first[1].metric("Precision (macro)", percent(test["precision_macro"]))
    first[2].metric("Recall (macro)", percent(test["recall_macro"]))
    first[3].metric("F1-score (macro)", percent(test["f1_macro"]))
    second = st.columns(4)
    second[0].metric("APCER", percent(test["apcer"]), help="Spoofs wrongly accepted as real (lower is better)")
    second[1].metric("BPCER", percent(test["bpcer"]), help="Real faces wrongly rejected (lower is better)")
    second[2].metric("ACER", percent(test["acer"]), help="Average of APCER and BPCER")
    second[3].metric("ROC-AUC", "n/a" if test["roc_auc"] is None else f"{test['roc_auc']:.3f}")

    image_columns = st.columns(2)
    for column, name, caption in ((image_columns[0], "confusion_matrix_test.png", "Confusion matrix (test)"),
                                  (image_columns[1], "training_curves.png", "Training curves")):
        path = settings.PLOTS_DIR / name
        if path.is_file():
            column.image(str(path), caption=caption, use_column_width=True)

    with st.expander("Training settings"):
        st.json(report.get("settings", {}))


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title=settings.APP_TITLE, page_icon=settings.APP_ICON, layout="wide")
    settings.setup_logging()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    try:
        db = get_database()
    except DatabaseError as error:
        st.error(f"The database could not be opened: {error}")
        st.stop()

    st.sidebar.title(f"{settings.APP_ICON} Anti-Spoofing")
    page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
    st.sidebar.divider()
    if model_available():
        st.sidebar.success("Model: ready")
    else:
        st.sidebar.warning("Model: not trained yet")
    st.sidebar.caption(f"Device: {settings.get_device()}")

    if page != "Live Camera":
        st.session_state.camera_on = False  # leaving the live page always stops the camera

    try:
        if page == "Home":
            page_home(db)
        elif page == "Live Camera":
            page_live(db)
        elif page == "Image Test":
            page_image_test(db)
        elif page == "History":
            page_history(db)
        else:
            page_performance()
    except DatabaseError as error:
        st.error(f"Database problem: {error}")


main()
