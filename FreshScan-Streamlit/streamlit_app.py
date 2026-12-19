from pathlib import Path

import streamlit as st

import predictor

SAMPLES = Path(__file__).parent / "samples"
LOW_CONFIDENCE = 0.75
FRESHNESS_NOTE = {
    "Fresh": "It looks fresh.",
    "Semi-Fresh": "It has started losing freshness. It is better to use it soon.",
    "Rotten": "It looks spoiled.",
}

st.set_page_config(page_title="FreshScan", page_icon="🍃", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    predictor.load()
    return True


def show_result(res: dict) -> None:
    st.subheader("Your freshness report")
    c1, c2 = st.columns(2)
    c1.metric("Detected fruit", res["fruit"], f"{res['fruit_confidence']:.1%} confidence", delta_color="off")
    c2.metric("Freshness", res["freshness"], f"{res['freshness_confidence']:.1%} confidence", delta_color="off")
    st.info(FRESHNESS_NOTE[res["freshness"]])
    if min(res["fruit_confidence"], res["freshness_confidence"]) < LOW_CONFIDENCE:
        st.warning("The model is not very sure about this photo. Try a clearer, well-lit photo of one item.")
    st.write("**Freshness breakdown**")
    for name, p in res["freshness_probabilities"].items():
        st.progress(p, text=f"{name}: {p:.1%}")


st.title("🍃 FreshScan")
st.caption("Upload a photo of a fruit or vegetable to see what it is and how fresh it looks.")
st.caption("Supported: " + ", ".join(predictor.FRUIT_CLASSES) + ". Other produce will be forced into one of these.")

load_model()

tab_upload, tab_sample = st.tabs(["Upload a photo", "Try a sample"])
data = None
with tab_upload:
    up = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up is not None:
        data = up.getvalue()
with tab_sample:
    files = sorted(SAMPLES.glob("*.jpg"))
    if files:
        choice = st.selectbox("Sample image", files, format_func=lambda p: p.stem.replace("_", " ").title(), index=None,
                              placeholder="Choose a sample")
        if choice is not None:
            data = choice.read_bytes()

if data:
    st.image(data, width=280)
    try:
        show_result(predictor.predict(data))
    except predictor.InvalidImageError:
        st.error("Could not read this image. Please upload a JPG, PNG, BMP or WEBP file.")
    except predictor.PredictorError as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
st.caption("FreshScan is a visual classification prototype. It does not guarantee food safety.")
