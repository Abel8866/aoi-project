import streamlit as st
import sqlite3
import pandas as pd
import json
from pathlib import Path


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PCB AOI Dashboard",
    page_icon="🔍",
    layout="wide"
)


# ==========================================
# DATABASE CONNECTION
# ==========================================

DATABASE_PATH = Path("aoi_database.db")


def get_database_connection():
    return sqlite3.connect(DATABASE_PATH)


def load_inspections():

    connection = get_database_connection()

    query = """
        SELECT
            id,
            timestamp,
            status,
            defect_count,
            defects,
            inference_time_ms,
            image_path
        FROM inspections
        ORDER BY id DESC
    """

    dataframe = pd.read_sql_query(query, connection)

    connection.close()

    return dataframe


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.title("PCB Automated Optical Inspection System")

st.markdown(
    "### AI-Based PCB Defect Detection and Inspection Dashboard"
)

st.divider()


# ==========================================
# LOAD DATABASE
# ==========================================

if not DATABASE_PATH.exists():

    st.error("Database file not found.")

    st.stop()


df = load_inspections()


if df.empty:

    st.warning("No inspection records available.")

    st.stop()


# ==========================================
# OVERVIEW METRICS
# ==========================================

total = len(df)

passed = len(df[df["status"] == "PASS"])

failed = len(df[df["status"] == "FAIL"])

errors = len(df[df["status"] == "ERROR"])


st.subheader("Inspection Overview")


col1, col2, col3, col4 = st.columns(4)


col1.metric("Total Inspections", total)

col2.metric("PASS", passed)

col3.metric("FAIL", failed)

col4.metric("ERROR", errors)


st.divider()


# ==========================================
# INSPECTION HISTORY
# ==========================================

st.subheader("Inspection History")


display_df = df[
    [
        "id",
        "timestamp",
        "status",
        "defect_count",
        "inference_time_ms"
    ]
].copy()


display_df.columns = [
    "Inspection ID",
    "Timestamp",
    "Status",
    "Defect Count",
    "Inference Time (ms)"
]


st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)


st.divider()


# ==========================================
# DEFECT ANALYSIS
# ==========================================

st.subheader("Defect Analysis")


defect_counts = {}


for defect_json in df["defects"]:

    if not defect_json:
        continue

    try:

        defects = json.loads(defect_json)

        for defect in defects:

            class_name = defect.get(
                "class_name",
                "Unknown"
            )

            defect_counts[class_name] = (
                defect_counts.get(class_name, 0) + 1
            )

    except (json.JSONDecodeError, TypeError):

        continue


if defect_counts:

    defect_df = pd.DataFrame(
        list(defect_counts.items()),
        columns=["Defect Type", "Count"]
    )

    st.bar_chart(
        defect_df.set_index("Defect Type")
    )

else:

    st.info("No detected defects available for analysis.")


st.divider()


# ==========================================
# INSPECTION DETAILS
# ==========================================

st.subheader("Inspection Details")


selected_id = st.selectbox(
    "Select Inspection ID",
    df["id"].tolist()
)


selected = df[df["id"] == selected_id].iloc[0]


col1, col2 = st.columns(2)


with col1:

    st.write("**Inspection ID:**", selected["id"])

    st.write("**Timestamp:**", selected["timestamp"])

    st.write("**Status:**", selected["status"])

    st.write("**Defect Count:**", selected["defect_count"])

    st.write(
        "**Inference Time:**",
        f"{selected['inference_time_ms']} ms"
    )


with col2:

    image_path = selected["image_path"]

    if image_path and Path(image_path).is_file():

        st.image(
            image_path,
            caption=f"Inspection {selected_id}",
            use_container_width=True
        )

    else:

        st.warning("Inspection image not found.")


# ==========================================
# DEFECT DETAILS
# ==========================================

st.subheader("Detected Defects")


try:

    defects = json.loads(selected["defects"])

except (json.JSONDecodeError, TypeError):

    defects = []


if defects:

    defect_details = pd.DataFrame(defects)

    st.dataframe(
        defect_details,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info("No defects were recorded for this inspection.")


st.divider()


st.caption(
    "PCB Automated Optical Inspection System | "
    "AI-Based Quality Inspection"
)