import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates
from dataset_gen import LETTERS, FONTS, WIDTH, HEIGHT, render_letter, _get_font
from utils import IDX2LABEL

SCALE = 20
CANVAS_SIZE = WIDTH * SCALE  # 400 px


def _render_pixel_display(pixels):
    """Render 20x20 pixel array as a display image: white pixels on black background with grid."""
    img = Image.new('RGB', (CANVAS_SIZE, CANVAS_SIZE), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)
    for row in range(HEIGHT):
        for col in range(WIDTH):
            if pixels[row, col] > 0.5:
                x0, y0 = col * SCALE, row * SCALE
                draw.rectangle([x0, y0, x0 + SCALE - 1, y0 + SCALE - 1], fill=(255, 255, 255))
    # Grid lines
    for i in range(0, CANVAS_SIZE + 1, SCALE):
        draw.line([(i, 0), (i, CANVAS_SIZE)], fill=(55, 55, 55), width=1)
        draw.line([(0, i), (CANVAS_SIZE, i)], fill=(55, 55, 55), width=1)
    return img


with st.sidebar:
    st.header("Predict settings")
    sel_letter = st.selectbox("Select letter", LETTERS)
    sel_font   = st.selectbox("Font", FONTS)
st.title("Predict")

if 'model' not in st.session_state:
    st.warning("Train a model first.")
    st.stop()

model = st.session_state['model']

tab1, tab2 = st.tabs(["Font Prediction", "Pixel Editor"])

# ── Tab 1: font-based prediction ──────────────────────────────
with tab1:
    col1, col2 = st.columns([1, 2])
    with col1:
        run_pred = st.button("Predict", key="pred_font")

    if run_pred:
        x_clean = render_letter(sel_letter, _get_font(sel_font))
        pred_label = IDX2LABEL[model.predict(x_clean.reshape(1, -1))[0]]
        correct = (pred_label == sel_letter)

        with col2:
            fig, ax = plt.subplots(figsize=(2, 2))
            ax.imshow(x_clean.reshape(WIDTH, HEIGHT), cmap='gray')
            ax.axis('off')
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)

        verdict = "✅ Correct!" if correct else f"❌ Wrong! True label: **{sel_letter}**"
        st.markdown(f"### Prediction: `{pred_label}`  {verdict}")

        if hasattr(model, 'predict_proba'):
            scores = model.predict_proba(x_clean.reshape(1, -1))[0]
            top5   = np.argsort(scores)[::-1][:5]
            st.markdown("**Top-5 scores:**")
            for idx in top5:
                bar = "█" * int(20 * max(0, scores[idx]) / (max(scores) + 1e-9))
                st.text(f"  {IDX2LABEL[idx]}  {scores[idx]:+.3f}  {bar}")

# ── Tab 2: pixel editor ────────────────────────────────────────
with tab2:
    if 'pixels' not in st.session_state:
        st.session_state.pixels = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    if 'px_click_key' not in st.session_state:
        st.session_state.px_click_key = 0

    left, right = st.columns([1, 2])

    with left:
        if st.button("Load letter onto canvas", key="load_letter"):
            x_arr = render_letter(sel_letter, _get_font(sel_font)).reshape(HEIGHT, WIDTH)
            st.session_state.pixels = x_arr.copy()
            st.session_state.px_click_key += 1  # reset click state

        tool = st.radio("Tool", ["Eraser", "Pen"], key="px_tool")

    with right:
        display_img = _render_pixel_display(st.session_state.pixels)
        coords = streamlit_image_coordinates(
            display_img,
            key=f"px_editor_{st.session_state.px_click_key}",
        )

        if coords is not None:
            row = int(coords['y']) // SCALE
            col = int(coords['x']) // SCALE
            if 0 <= row < HEIGHT and 0 <= col < WIDTH:
                st.session_state.pixels[row, col] = 0.0 if "Eraser" in tool else 1.0
                st.session_state.px_click_key += 1
                st.rerun()

    if st.button("Predict from drawing", key="pred_draw"):
        x_input = st.session_state.pixels.flatten()

        pred_label = IDX2LABEL[model.predict(x_input.reshape(1, -1))[0]]
        correct = (pred_label == sel_letter)

        c1, c2 = st.columns([1, 1])
        with c1:
            fig, ax = plt.subplots(figsize=(2, 2))
            ax.imshow(x_input.reshape(HEIGHT, WIDTH), cmap='gray')
            ax.set_title("Model input (20×20)")
            ax.axis('off')
            st.pyplot(fig, clear_figure=True)

        with c2:
            verdict = "✅ Correct!" if correct else f"❌ Wrong! True label: **{sel_letter}**"
            st.markdown(f"### Prediction: `{pred_label}`")
            st.markdown(verdict)

            if hasattr(model, 'predict_proba'):
                scores = model.predict_proba(x_input.reshape(1, -1))[0]
                top5   = np.argsort(scores)[::-1][:5]
                st.markdown("**Top-5 scores:**")
                for idx in top5:
                    bar = "█" * int(20 * max(0, scores[idx]) / (max(scores) + 1e-9))
                    st.text(f"  {IDX2LABEL[idx]}  {scores[idx]:+.3f}  {bar}")
