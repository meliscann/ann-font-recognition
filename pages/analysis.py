import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from dataset_gen import LETTERS, WIDTH, HEIGHT, render_letter, _get_font
from utils import plot_confusion_matrix, load_data, IDX2LABEL

st.title("Analysis")

if 'model' not in st.session_state:
    st.warning("Train a model first.")
    st.stop()

_m  = st.session_state['model']
_xt = st.session_state.get('X_test')
_yt = st.session_state.get('y_test')
_X  = st.session_state.get('X')
_y  = st.session_state.get('y')

tab_confusion, tab_errors = st.tabs(["Confusion Matrix", "Errors"])

with tab_confusion:
    if _xt is not None and _X is not None:
        choice = st.radio("Dataset", ["Test", "Train"], horizontal=True)
        data   = (_xt, _yt) if choice == "Test" else (_X, _y)
        st.pyplot(plot_confusion_matrix(_m, *data), clear_figure=True)
    elif _X is not None:
        st.pyplot(plot_confusion_matrix(_m, _X, _y), clear_figure=True)
    else:
        st.warning("No training data found. Please retrain the model.")

with tab_errors:
    if 'df' not in st.session_state:
        st.warning("Dataset not found. Please retrain the model.")
        st.stop()

    df = st.session_state['df']
    X_all, y_all = load_data(df)
    preds = _m.predict(X_all)
    wrong = preds != y_all

    total, n_wrong = len(df), int(wrong.sum())

    col1, col2, col3 = st.columns(3)
    col1.metric("Total sample", total)
    col2.metric("Wrong predictions", n_wrong)
    col3.metric("Accuracy", f"{(total - n_wrong) / total * 100:.1f}%")

    if n_wrong == 0:
        st.success("All samples were predicted correctly")
        st.stop()

    wrong_df = df[wrong].copy()
    wrong_df['predicted'] = [IDX2LABEL[p] for p in preds[wrong]]

    st.divider()
    st.subheader("Errors grouped by letter")

    for letter in LETTERS:
        group = wrong_df[wrong_df['label'] == letter]
        if group.empty:
            continue

        with st.expander(f"**{letter}** — {len(group)} error"):
            fonts_in_group = group['font'].tolist()
            preds_in_group = group['predicted'].tolist()
            n_cols = 4
            for row_start in range(0, len(fonts_in_group), n_cols):
                batch_fonts = fonts_in_group[row_start:row_start + n_cols]
                batch_preds = preds_in_group[row_start:row_start + n_cols]
                cols = st.columns(n_cols)
                for col, font_name, pred in zip(cols, batch_fonts, batch_preds):
                    img = render_letter(letter, _get_font(font_name)).reshape(HEIGHT, WIDTH)
                    fig, ax = plt.subplots(figsize=(1.5, 1.5))
                    ax.imshow(img, cmap='gray')
                    ax.set_title(f"→ {pred}", fontsize=9, color='#e05c5c', fontweight='bold')
                    ax.set_xlabel(font_name, fontsize=6, color='gray')
                    ax.axis('off')
                    fig.tight_layout(pad=0.2)
                    col.pyplot(fig, clear_figure=True)
