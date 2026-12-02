import hashlib
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, UnidentifiedImageError
from pathlib import Path
import pandas as pd
import plotly.express as px

from inference import AnomalyDetector


# ==================== PAGE CONFIG ====================

st.set_page_config(
    page_title="Industrial AI Inspector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent


# ==================== CUSTOM CSS ====================

css_path = BASE_DIR / "style.css"

if css_path.exists():
    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


# ==================== MODEL LOADING ====================

@st.cache_resource
def load_detector():
    return AnomalyDetector()


# ==================== SIDEBAR ====================

with st.sidebar:

    st.markdown("## ◈ AI INSPECTOR")

    st.caption("INTELLIGENT QUALITY CONTROL")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Visual Inspection",
            "Performance Analytics",
            "About the Project"
        ]
    )

    st.divider()

    st.markdown("### System Configuration")

    st.write("**Model:** ResNet18")
    st.write("**Device:** CPU")
    st.write("**Resolution:** 320 × 320")
    st.write("**Feature Dimension:** 512")
    st.write("**Memory Bank:** 209 samples")

    st.divider()

    st.link_button(
        "View GitHub Repository",
        "https://github.com/HADASSAHMOL2024/"
        "Industrial-Visual-Anomaly-Detection",
        use_container_width=True
    )

    st.caption(
        "Non-commercial AI research demonstration."
    )


# ==================== HEADER ====================

st.markdown("""
<div class="hero">
    <div class="eyebrow">
        COMPUTER VISION / QUALITY INTELLIGENCE
    </div>
    <h1>Industrial AI Inspector</h1>
    <p>
        Intelligent visual anomaly detection powered
        by deep learning.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================== PERFORMANCE METRICS ====================

st.caption("BENCHMARK RESULTS · MVTEC AD BOTTLE DATASET")

c1, c2, c3, c4 = st.columns(4)

c1.metric("ROC-AUC", "99.37%")
c2.metric("Accuracy", "92.77%")
c3.metric("Precision", "100%")
c4.metric("F1-score", "95.00%")

st.divider()


# ==================== VISUAL INSPECTION ====================

if page == "Visual Inspection":

    st.subheader("Visual Inspection")

    st.caption(
        "Select a sample image or upload your own "
        "image for AI-powered inspection."
    )

    st.info(
        "Designed for MVTec AD bottle inspection images. "
        "Unfamiliar bottle designs, lighting conditions "
        "or camera angles may trigger anomaly detection."
    )

    source = st.radio(
        "Select image source",
        [
            "Upload Image",
            "Normal Sample",
            "Defective Sample"
        ],
        horizontal=True
    )

    image = None

    try:

        if source == "Upload Image":

            uploaded_file = st.file_uploader(
                "Upload inspection image",
                type=["jpg", "jpeg", "png"]
            )

            if uploaded_file is not None:
                image = Image.open(
                    uploaded_file
                ).convert("RGB")

        elif source == "Normal Sample":

            image = Image.open(
                BASE_DIR / "samples" / "normal.png"
            ).convert("RGB")

        elif source == "Defective Sample":

            image = Image.open(
                BASE_DIR / "samples" / "defective.png"
            ).convert("RGB")

    except (OSError, UnidentifiedImageError):

        st.error("Unable to load the selected image.")


    if image is not None:

        # Identify the current image

        image_id = hashlib.sha256(
            str(image.size).encode() + image.tobytes()
        ).hexdigest()

        # Reset results only when the image changes

        if st.session_state.get("image_id") != image_id:

            st.session_state["image_id"] = image_id
            st.session_state["result"] = None

        left, right = st.columns([1, 1])

        with left:

            st.markdown("### Inspection Image")

            st.image(
                image,
                use_container_width=True
            )

            st.caption(
                f"Original resolution: "
                f"{image.width} × {image.height}"
            )

            st.caption(f"Image source: {source}")


        with right:

            st.markdown("### AI Analysis")

            if st.button(
                "Analyze Image",
                type="primary",
                use_container_width=True
            ):

                st.session_state["result"] = None

                try:

                    with st.spinner(
                        "Analyzing visual features..."
                    ):

                        detector = load_detector()

                        st.session_state["result"] = (
                            detector.predict(image)
                        )

                except Exception as error:

                    st.error(f"Analysis failed: {error}")


            result = st.session_state.get("result")

            if result is not None:

                score = result["anomaly_score"]
                threshold = result["threshold"]

                if result["is_defective"]:

                    result_color = "#F87171"

                    st.markdown("""
                    <div class="result defective">
                        <small>INSPECTION RESULT</small>
                        <h2>ANOMALY DETECTED</h2>
                        <p>Visual deviation above threshold</p>
                    </div>
                    """, unsafe_allow_html=True)

                else:

                    result_color = "#34D399"

                    st.markdown("""
                    <div class="result normal">
                        <small>INSPECTION RESULT</small>
                        <h2>NORMAL</h2>
                        <p>No anomaly above threshold</p>
                    </div>
                    """, unsafe_allow_html=True)


                # Anomaly score gauge

                gauge_max = max(
                    threshold * 2,
                    score * 1.2
                )

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=score,

                        number={
                            "valueformat": ".4f",
                            "font": {
                                "color": result_color,
                                "size": 36
                            }
                        },

                        title={
                            "text": "Anomaly Score",
                            "font": {
                                "size": 18,
                                "color": "#E2E8F0"
                            }
                        },

                        gauge={

                            "axis": {
                                "range": [0, gauge_max],
                                "tickcolor": "#94A3B8"
                            },

                            "bar": {
                                "color": result_color
                            },

                            "bgcolor": "#101B2D",

                            "borderwidth": 1,

                            "bordercolor": "#334155",

                            "steps": [
                                {
                                    "range": [0, threshold],
                                    "color": "#064E3B"
                                },
                                {
                                    "range": [
                                        threshold,
                                        gauge_max
                                    ],
                                    "color": "#7F1D1D"
                                }
                            ],

                            "threshold": {
                                "line": {
                                    "color": "#F8FAFC",
                                    "width": 4
                                },
                                "thickness": 0.85,
                                "value": threshold
                            }
                        }
                    )
                )

                gauge.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#E2E8F0"},
                    height=280,
                    margin={
                        "l": 25,
                        "r": 25,
                        "t": 60,
                        "b": 15
                    }
                )

                st.plotly_chart(
                    gauge,
                    use_container_width=True,
                    config={"displayModeBar": False}
                )

                m1, m2 = st.columns(2)

                m1.metric(
                    "Detection Threshold",
                    f"{threshold:.4f}"
                )

                m2.metric(
                    "Processing Time",
                    f"{result['processing_time_ms']:.2f} ms"
                )

                with st.expander("Technical Details"):

                    st.write("**Model:** ResNet18")

                    st.write(
                        "**Feature Dimension:**",
                        result["feature_dimension"]
                    )

                    st.write(
                        "**Distance Metric:** Euclidean"
                    )

                    st.write(
                        "**Memory Bank:** 209 reference vectors"
                    )

                    st.write("**Inference Device:** CPU")

                st.caption(
                    "Anomaly scores represent feature-space "
                    "distances, not confidence probabilities."
                )

            else:

                st.markdown("""
                <div class="waiting">
                    <h3>Ready for inspection</h3>
                    <p>
                        Click Analyze Image to begin
                        AI-powered visual inspection.
                    </p>
                </div>
                """, unsafe_allow_html=True)

    else:

        st.session_state["image_id"] = None
        st.session_state["result"] = None

        st.markdown("""
        <div class="waiting">
            <h3>Awaiting inspection image</h3>
            <p>
                Upload an image or select one of our
                built-in inspection samples.
            </p>
        </div>
        """, unsafe_allow_html=True)



# ==================== PERFORMANCE ANALYTICS ====================

elif page == "Performance Analytics":

    st.subheader("Experimental Performance")

    st.caption(
        "Comparative evaluation of three ResNet18 "
        "feature extraction configurations."
    )

    results = pd.DataFrame({

        "Experiment": [
            "Baseline",
            "Resolution Optimization",
            "Multi-Layer Features"
        ],

        "Accuracy": [
            90.36, 92.77, 92.77
        ],

        "Precision": [
            98.25, 100.0, 100.0
        ],

        "Recall": [
            88.89, 90.48, 90.48
        ],

        "F1-score": [
            93.33, 95.0, 95.0
        ],

        "ROC-AUC": [
            99.37, 99.37, 99.37
        ]
    })

    chart_data = results.melt(
        id_vars="Experiment",
        var_name="Metric",
        value_name="Performance"
    )

    fig = px.bar(
        chart_data,
        x="Metric",
        y="Performance",
        color="Experiment",
        barmode="group",
        template="plotly_dark",
        color_discrete_sequence=[
            "#64748b",
            "#14b8a6",
            "#3b82f6"
        ]
    )

    fig.update_layout(
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        yaxis_title="Performance (%)",
        xaxis_title="",
        yaxis_range=[0, 110]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        results,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    st.subheader("Memory Efficiency")

    memory_data = pd.DataFrame({

        "Experiment": [
            "Baseline",
            "Resolution Optimization",
            "Multi-Layer Features"
        ],

        "Memory (KiB)": [
            418, 418, 731.5
        ]
    })

    memory_fig = px.bar(
        memory_data,
        x="Experiment",
        y="Memory (KiB)",
        color="Experiment",
        template="plotly_dark",
        color_discrete_sequence=[
            "#64748b",
            "#14b8a6",
            "#3b82f6"
        ]
    )

    memory_fig.update_layout(
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        showlegend=False
    )

    st.plotly_chart(
        memory_fig,
        use_container_width=True
    )

    st.success(
        "Experiment 002 was selected based on "
        "classification performance and memory efficiency."
    )


# ==================== ABOUT ====================

elif page == "About the Project":

    st.subheader("About Industrial AI Inspector")

    st.markdown("""
    Industrial AI Inspector is a computer vision research
    application designed to identify visual anomalies in
    bottle inspection images.

    ### Methodology

    - Pretrained ResNet18 feature extraction
    - ImageNet-based image normalization
    - Nearest-neighbour memory bank
    - Euclidean distance anomaly scoring
    - Leave-one-out threshold estimation
    - Resolution and feature extraction optimization

    ### Dataset

    MVTec Anomaly Detection Dataset — Bottle Category

    - 209 normal training images
    - 83 test images
    - 20 normal test images
    - 63 defective test images

    ### Research Findings

    Increasing the image resolution from 224 × 224
    to 320 × 320 improved classification accuracy.

    Multi-layer feature extraction increased memory
    requirements without improving classification
    performance on the evaluated test set.

    ### Limitations

    - Evaluated on a single industrial object category.
    - Six defective images were missed during testing.
    - Does not provide spatial defect localization.
    - Experimental comparisons used the same test set.
    - Not intended for production quality-control decisions.

    ### Developer

    **Hadassah Mol Raju**

    M.Tech — Artificial Intelligence & Software Engineering
    """)

    st.link_button(
        "GitHub",
        "https://github.com/HADASSAHMOL2024"
    )

    st.link_button(
        "Developer Portfolio",
        "https://hadassahmol2024.github.io/"
    )


# ==================== FOOTER ====================

st.divider()

st.markdown("""
<div class="footer">
    INDUSTRIAL AI INSPECTOR
    <br>
    Deep Learning · Computer Vision · Intelligent Inspection
</div>
""", unsafe_allow_html=True)

st.divider()

st.caption(
    "Dataset: MVTec Anomaly Detection Dataset (MVTec AD) — "
    "Bottle Category. © MVTec Software GmbH. "
    "Licensed under CC BY-NC-SA 4.0."
)

st.caption(
    "[Dataset Source](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)"
    " | "
    "[Dataset License](https://creativecommons.org/licenses/by-nc-sa/4.0/)"
)

st.caption(
    "The reference memory bank contains feature vectors derived "
    "from MVTec AD training images. This demonstration is intended "
    "for non-commercial educational and research purposes only."
)
