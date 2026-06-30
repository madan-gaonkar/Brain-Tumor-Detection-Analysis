import streamlit as st
from PIL import Image

from predict import predict
from model import classes

st.set_page_config(
    page_title="Brain Tumor Analysis",
    layout="centered"
)

st.title("🧠 Brain Tumor MRI Analysis")

st.write("Upload an MRI image for prediction.")

uploaded_file = st.file_uploader(
    "Choose an MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded MRI",
        use_container_width=True
    )

    with st.spinner("Analyzing MRI..."):

        prediction, confidence, probabilities = predict(image)

    st.success("Analysis Complete")

    st.subheader("Prediction")
    st.write(f"**{prediction.upper()}**")

    st.subheader("Confidence")
    st.write(f"{confidence:.2f}%")

    st.subheader("Class Probabilities")

    for cls, prob in zip(classes, probabilities):
        st.progress(float(prob))
        st.write(f"{cls}: {prob*100:.2f}%")