import streamlit as st
import numpy as np
from dataset_gen import generate_dataset, FONTS
from models import Perceptron, MLP, accuracy as acc_fn
from utils import load_data, plot_loss_acc

with st.sidebar:
    n_fonts = st.slider("Number of fonts", 1, len(FONTS), len(FONTS), step=1,
                        help=f"Total {len(FONTS)} fonts available. Selected: first N fonts.")
    st.caption(f"{n_fonts} font × 26 letters = **{n_fonts * 26} samples**")
    if st.button("Generate Dataset", type="primary"):
        with st.spinner("Generating dataset…"):
            st.session_state['df'] = generate_dataset(fonts=FONTS[:n_fonts])
        st.success(f"Generated {len(st.session_state['df'])} samples.")

    st.divider()
    st.header("Parameters")
    seed = st.number_input("Random seed", value=42, step=1)
    algo = st.selectbox("Algorithm", ["MLP (Backpropagation)", "Perceptron"])
    lr = st.slider("Learning rate (α)", 0.01, 1.0, 0.05, step=0.01, format="%.2f")
    epochs = st.slider("Max epochs", 100, 5000, 1000, step=50)
    if "MLP" in algo:
        n_hidden   = st.slider("Hidden layer count", 1, 4, 1, step=1)
        hidden     = st.slider("Hidden layer size", 16, 256, 128, step=16)
        batch_size = st.slider("Batch size", 4, 256, 32, step=4)
    else:
        n_hidden, hidden, batch_size = 1, 128, 32

    st.divider()
    st.header("Train / Test Split")
    SPLIT_OPTIONS = {"80 / 20": 0.8, "70 / 30": 0.7, "90 / 10": 0.9, "60 / 40": 0.6}
    split_label = st.radio("Train / Test", list(SPLIT_OPTIONS.keys()), horizontal=True)
    train_ratio = SPLIT_OPTIONS[split_label]

st.title("Train")

if 'df' not in st.session_state:
    st.info("Generate a dataset from the sidebar to begin.")
    st.stop()

df      = st.session_state['df']
X_all, y_all = load_data(df)
n       = len(X_all)
n_train = int(n * train_ratio)
idx     = np.random.default_rng(int(seed)).permutation(n)
X_train, y_train = X_all[idx[:n_train]], y_all[idx[:n_train]]
X_test,  y_test  = X_all[idx[n_train:]], y_all[idx[n_train:]]
X, y = X_train, y_train

st.success(
    f"Dataset: **{n} samples** | "
    f"Train: **{len(X_train)}** (%{int(train_ratio*100)}) | "
    f"Test: **{len(X_test)}** (%{100 - int(train_ratio*100)})"
)

if st.button("▶ Start Training", type="primary"):
    model = (
        MLP(lr=lr, epochs=epochs, hidden_size=hidden, n_hidden=n_hidden, seed=int(seed), batch_size=batch_size)
        if "MLP" in algo else
        Perceptron(lr=lr, epochs=epochs, seed=int(seed))
    )

    progress_bar = st.progress(0)
    status_txt = st.empty()
    chart_slot = st.empty()
    loss_hist, acc_hist = [], []

    def cb(ep, loss, acc):
        loss_hist.append(loss); acc_hist.append(acc)
        progress_bar.progress(min(ep / epochs, 1.0))
        status_txt.markdown(f'<span style="color:#22c55e;font-weight:600;">Epoch {ep}/{epochs} — Loss: {loss:.4f} — Acc: {acc:.3f}</span>', unsafe_allow_html=True)
        if ep % max(1, epochs // 40) == 0 or ep == epochs or acc == 1.0:
            chart_slot.pyplot(plot_loss_acc(loss_hist, acc_hist), clear_figure=True)

    with st.spinner("Training…"):
        model.fit(X, y, callback=cb)

    progress_bar.progress(1.0)
    st.session_state.update({'model': model, 'algo': algo,
                              'X_test': X_test, 'y_test': y_test,
                              'X': X, 'y': y})

    train_acc = model.acc_history[-1]
    test_acc  = acc_fn(model.predict(X_test), y_test) if X_test is not None else None
    st.session_state['train_acc'] = train_acc
    st.session_state['test_acc']  = test_acc

    st.success("✓ Training complete")
    m1, m2 = st.columns(2)
    m1.metric("Train Accuracy", f"{train_acc*100:.1f}%")
    if test_acc is not None:
        m2.metric("Test Accuracy", f"{test_acc*100:.1f}%")
    st.pyplot(plot_loss_acc(model.loss_history, model.acc_history), clear_figure=True)

elif 'model' in st.session_state:
    m = st.session_state['model']
    m1, m2 = st.columns(2)
    m1.metric("Train Accuracy", f"{st.session_state['train_acc']*100:.1f}%")
    if st.session_state.get('test_acc') is not None:
        m2.metric("Test Accuracy", f"{st.session_state['test_acc']*100:.1f}%")
    st.pyplot(plot_loss_acc(m.loss_history, m.acc_history), clear_figure=True)
    st.info(f"Last trained: **{st.session_state['algo']}**")
else:
    st.info("Press 'Start Training' to begin.")
