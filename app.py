"""
Sketch Colorizer — Streamlit Web App
Wraps the colorization model with a beautiful drag-and-drop UI.
"""
import io
import os
import sys
import time
import zipfile

# ── GPU/TF settings: must be set BEFORE tensorflow is imported ───────────────
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")     # suppress C++ logs
# Allow TF to see the GPU; do NOT force CPU-only thread counts
os.environ.pop("CUDA_VISIBLE_DEVICES", None)            # ensure GPU is visible

import cv2
import numpy as np
from PIL import Image
import streamlit as st

# ── page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="Sketch Colorizer",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── paths ────────────────────────────────────────────────────────────────────
ROOT    = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT, "src")
DEFAULT_CKPT = os.path.join(ROOT, "checkpoint", "model.ckpt")
sys.path.insert(0, SRC_DIR)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap');

  html, body, [class*="css"] { font-family:'Inter',sans-serif; }

  .stApp {
    background: linear-gradient(135deg,#0f0c29 0%,#1a1040 45%,#24243e 100%);
    min-height:100vh;
  }

  /* ── Hero ── */
  .hero { text-align:center; padding:2.4rem 1rem 1.2rem; }
  .hero h1 {
    font-family:'Space Grotesk',sans-serif; font-size:clamp(2rem,4.5vw,3.2rem);
    font-weight:700;
    background:linear-gradient(90deg,#a78bfa,#818cf8,#38bdf8);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text;
    margin:0; line-height:1.1;
  }
  .hero p { color:#94a3b8; font-size:1.05rem; margin:.5rem 0 0; }

  /* ── Glass card ── */
  .glass-card {
    background:rgba(255,255,255,0.05);
    border:1px solid rgba(255,255,255,0.10);
    border-radius:16px; padding:1.5rem;
    backdrop-filter:blur(12px); margin-bottom:1rem;
  }

  /* ── Labels ── */
  .section-label {
    font-size:.72rem; font-weight:600; letter-spacing:.12em;
    text-transform:uppercase; color:#818cf8; margin-bottom:.5rem;
  }

  /* ── Badge ── */
  .badge {
    display:inline-block; padding:.2rem .7rem; border-radius:999px;
    font-size:.76rem; font-weight:600;
    background:rgba(129,140,248,.18); color:#818cf8;
    border:1px solid rgba(129,140,248,.35); margin-top:.3rem;
  }
  .badge-green { background:rgba(52,211,153,.15); color:#34d399; border-color:rgba(52,211,153,.3); }
  .badge-red   { background:rgba(248,113,113,.15); color:#f87171; border-color:rgba(248,113,113,.3); }

  /* ── Buttons ── */
  .stButton>button {
    background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;
    color:white!important; border:none!important; border-radius:10px!important;
    padding:.55rem 1.4rem!important; font-weight:600!important; font-size:.95rem!important;
    width:100%; transition:opacity .2s,transform .15s!important;
  }
  .stButton>button:hover { opacity:.88!important; transform:translateY(-1px)!important; }

  .stDownloadButton>button {
    background:linear-gradient(135deg,#0ea5e9,#38bdf8)!important;
    color:white!important; border:none!important; border-radius:10px!important;
    font-weight:600!important; width:100%;
  }

  /* ── File uploader ── */
  [data-testid="stFileUploader"] {
    background:rgba(255,255,255,.04)!important;
    border:2px dashed rgba(129,140,248,.4)!important;
    border-radius:14px!important; padding:.8rem!important;
  }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {
    background:rgba(15,12,41,.9)!important;
    border-right:1px solid rgba(255,255,255,.08);
  }
  [data-testid="stSidebar"] * { color:#e2e8f0!important; }

  /* caption under variant */
  .var-cap { text-align:center; color:#64748b; font-size:.8rem; margin-top:.2rem; }

  /* Hide streamlit chrome */
  #MainMenu, footer, header { visibility:hidden; }
  hr { border-color:rgba(255,255,255,.07)!important; }
</style>
""", unsafe_allow_html=True)


# ── model loading (TF1-style, built once per process) ───────────────────────
import threading

@st.cache_resource(show_spinner=False)
def get_session_and_model(ckpt_path: str):
    """Build Colorization graph and restore weights. Cached across reruns."""
    import tensorflow as tf  # noqa: PLC0415
    tf.compat.v1.disable_eager_execution()
    from model import ColorizerModel  # noqa: PLC0415

    model_obj = ColorizerModel()
    cfg = tf.compat.v1.ConfigProto()
    cfg.gpu_options.allow_growth = True          # don't pre-allocate all VRAM
    cfg.gpu_options.per_process_gpu_memory_fraction = 0.9
    cfg.allow_soft_placement = True              # fall back to CPU if op unsupported
    cfg.log_device_placement = False
    # Run the full graph on GPU:0
    with tf.device("/GPU:0"):
        sess = tf.compat.v1.Session(config=cfg)
        sess.run(tf.compat.v1.global_variables_initializer())
        model_obj.saver.restore(sess, ckpt_path)
    return sess, model_obj


# GPU inference is fast; keep timeouts generous for safety
_INFER_TIMEOUT = {128: 60, 192: 90, 256: 120, 320: 180, 448: 280, 512: 360, 640: 540, 768: 720}
_INFER_EST     = {128: "~5 s", 192: "~10 s", 256: "~20 s", 320: "~40 s", 448: "~75 s", 512: "~100 s", 640: "~2.5 min", 768: "~4 min"}


def _run_in_thread(fn, timeout=600, tick_placeholder=None):
    """Run *fn* in a non-daemon thread; return (result, error) within *timeout* seconds.
    If tick_placeholder is given, updates it with elapsed time every second.
    """
    result, error = [None], [None]
    done_evt = threading.Event()

    def _worker():
        try:
            result[0] = fn()
        except Exception as exc:  # noqa: BLE001
            error[0] = exc
        finally:
            done_evt.set()

    t = threading.Thread(target=_worker, daemon=False)
    t.start()

    t0 = time.time()
    while not done_evt.wait(timeout=1.0):
        elapsed = time.time() - t0
        if tick_placeholder is not None:
            tick_placeholder.caption(f"⏳ Running… {elapsed:.0f}s elapsed (timeout at {timeout}s)")
        if elapsed >= timeout:
            return None, TimeoutError(
                f"Timed out after {timeout}s. "
                "Try a lower resolution or wait longer — CPU inference is slow for this model."
            )

    return result[0], error[0]


# ── image helpers ────────────────────────────────────────────────────────────
def prepare_input(pil_image: Image.Image, max_res: int = 256):
    """Resize image so the longer side ≤ max_res, pad to multiple of 32.
    Returns (batched_array, (padded_rows, padded_cols), original_pil_size).
    """
    orig_w, orig_h = pil_image.size

    # -- downscale if needed (keep aspect ratio) --------------------------------
    scale = min(max_res / max(orig_w, orig_h), 1.0)   # never upscale
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)
    if scale < 1.0:
        pil_image = pil_image.resize((new_w, new_h), Image.LANCZOS)

    img = np.array(pil_image.convert("L"), dtype=np.float32)
    rows, cols = img.shape[:2]
    dim_larger = max(rows, cols)
    pad = ((dim_larger // 32) + 1) * 32
    padded = np.zeros((pad, pad), dtype=np.float32)
    padded[:rows, :cols] = img
    return padded[np.newaxis, :, :, np.newaxis], (rows, cols), (orig_w, orig_h)


def postprocess(fake, dims, orig_size):
    rows, cols = dims
    orig_w, orig_h = orig_size
    out = fake[:, :rows, :cols]
    out = np.clip(out, 0, 255).astype(np.uint8)
    bgr_list = [cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for img in out]
    # upsample back to original resolution if we downscaled
    if (orig_w, orig_h) != (cols, rows):
        bgr_list = [
            cv2.resize(img, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
            for img in bgr_list
        ]
    return bgr_list


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def to_bytes(pil_img: Image.Image, fmt="PNG") -> bytes:
    buf = io.BytesIO(); pil_img.save(buf, format=fmt); return buf.getvalue()


def make_zip(variants, sketch_pil) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("sketch.png", to_bytes(sketch_pil))
        for i, bgr in enumerate(variants):
            zf.writestr(f"colorized_{i+1:02d}.png", to_bytes(bgr_to_pil(bgr)))
    return buf.getvalue()


# ── sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 .6rem'>
      <span style='font-size:2.6rem'>🎨</span>
      <div style='font-family:Space Grotesk,sans-serif;font-weight:700;
                  font-size:1.2rem;color:#a78bfa;margin-top:.3rem'>Sketch Colorizer</div>
      <div style='font-size:.76rem;color:#64748b;'>AI Powered</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown("**⚙️ Model Checkpoint**")
    ckpt_path = st.text_input(
        "ckpt", value=DEFAULT_CKPT,
        label_visibility="collapsed",
        placeholder="path/to/model.ckpt",
    )
    ckpt_ok = bool(ckpt_path) and os.path.exists(ckpt_path + ".index")
    if ckpt_ok:
        st.markdown('<span class="badge badge-green">✓ Checkpoint found</span>', unsafe_allow_html=True)
    elif ckpt_path:
        st.markdown('<span class="badge badge-red">✗ File not found</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge">No path set</span>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**🖼️ Inference Resolution**")
    max_res = st.select_slider(
        "max_res",
        options=[128, 192, 256, 320, 448, 512, 640, 768],
        value=256,
        label_visibility="collapsed",
        format_func=lambda v: (
            f"{v} px  ⚡ fast"         if v <= 192 else
            f"{v} px  ✅ balanced"     if v == 256 else
            f"{v} px  🎨 high quality" if v <= 512 else
            f"{v} px  🐢 very slow"
        ),
    )
    st.caption(
        f"Image is downscaled so the longer side ≤ **{max_res} px**, then upsampled back.  \n"
        "**256 px** = balanced. **512 px** = high quality. **640–768 px** = premium (slow on CPU)."
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**💡 Tips**")
    st.caption(
        "• Works with any B&W line art\n"
        "• Model generates **9 colorizations** per sketch\n"
        "• Runs on GPU — first run loads the model (~5 s)"
    )
    st.divider()

    # ── Semantic colour enhancement ──────────────────────────────────────────
    st.markdown("**🎨 Semantic Colour Enhancement**")
    use_semantic = st.checkbox("Enable object recognition", value=True, key="use_semantic")
    sem_strength = 0.55   # default even when checkbox is off
    if use_semantic:
        sem_strength = st.slider(
            "Enhancement strength", 0.20, 0.90, 0.55, 0.05,
            key="sem_strength",
            help="How strongly to shift detected regions toward real-life colours."
        )
        st.caption(
            "Detects sky, mountains, trees, flowers (pink/white/red/yellow/purple), "
            "buildings, walls, roofs, windows, doors, water, grass, sand & more — "
            "then applies real-life colour palettes to each zone."
        )
    st.divider()
    st.markdown("**📖 Backend Model**")
    st.caption(
        "*Colorizer U-Net*"
    )


# ── hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🎨 Sketch Colorizer</h1>
  <p>Upload any line-art sketch — the AI paints <strong>9 distinct colorizations</strong> in seconds.</p>
</div>
""", unsafe_allow_html=True)

# ── two-column layout ────────────────────────────────────────────────────────
left, right = st.columns([1, 2], gap="large")

with left:
    st.markdown('<div class="section-label">📤 Upload Sketch</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "sketch", type=["jpg","jpeg","png","bmp","webp"],
        label_visibility="collapsed",
    )

    sketch_pil = None
    if uploaded:
        sketch_pil = Image.open(uploaded).convert("RGB")
        st.image(sketch_pil, width="stretch")
        w, h = sketch_pil.size
        st.caption(f"📐 {w} × {h} px")

        colorize_clicked = st.button(
            "🚀  Colorize!",
            width="stretch",
            disabled=not ckpt_ok,
        )
        if not ckpt_ok:
            st.warning("Checkpoint not found. Check the path in the sidebar.")
    else:
        colorize_clicked = False

with right:
    st.markdown('<div class="section-label">✨ Colorized Variants</div>', unsafe_allow_html=True)

    if not uploaded:
        st.markdown("""
        <div class="glass-card" style="text-align:center;padding:4rem 2rem;">
          <div style="font-size:4rem;margin-bottom:.8rem;">🖌️</div>
          <div style="color:#94a3b8;font-size:1rem;">
            Upload a sketch on the left to generate colorized variants
          </div>
          <div style="color:#475569;font-size:.84rem;margin-top:.4rem;">
            The AI model produces 9 diverse colorizations per image
          </div>
        </div>
        """, unsafe_allow_html=True)

# ── run inference ─────────────────────────────────────────────────────────────
if colorize_clicked and sketch_pil and ckpt_ok:
    est           = _INFER_EST.get(max_res, "~30 s")
    infer_timeout = _INFER_TIMEOUT.get(max_res, 180)

    st.info(
        f"⚡ **GPU inference** — running on GPU at **{max_res} px** (expected {est}).",
        icon="🚀",
    )
    _prog = st.progress(0, text="🔮 Step 1/2 — Loading model…")
    _tick = st.empty()   # live elapsed-time counter
    try:
        t0 = time.time()

        # ── Step 1: load model ─────────────────────────────────────────
        def _load():
            return get_session_and_model(ckpt_path)
        res, load_err = _run_in_thread(_load, timeout=180, tick_placeholder=_tick)
        if load_err:
            raise load_err
        sess, model_obj = res
        _tick.empty()
        _prog.progress(40, text=f"✅ Model loaded — running inference at {max_res} px…")

        # ── Step 2: run inference ───────────────────────────────────────
        arr, dims, orig_size = prepare_input(sketch_pil, max_res=max_res)
        def _infer():
            return sess.run(model_obj.images_rgb_fake, feed_dict={model_obj.image_bw: arr})
        fake, infer_err = _run_in_thread(_infer, timeout=infer_timeout, tick_placeholder=_tick)
        if infer_err:
            raise infer_err
        _tick.empty()
        _prog.progress(90, text="✅ Inference done — post-processing…")

        variants = postprocess(fake, dims, orig_size)

        # ── Semantic colour enhancement ───────────────────────────────────────
        detected_names: list = []
        if use_semantic:
            try:
                import sys as _sys
                _src = os.path.join(ROOT, "src")
                if _src not in _sys.path:
                    _sys.path.insert(0, _src)
                from semantic_colorizer import semantic_enhance  # noqa
                _prog.progress(86, text="🎨 Object recognition & colour enhancement…")
                sketch_gray_np = np.array(sketch_pil.convert("L"), dtype=np.uint8)
                all_names: list = []
                enhanced_variants = []
                for _bgr in variants:
                    _sk = cv2.resize(sketch_gray_np, (_bgr.shape[1], _bgr.shape[0]),
                                     interpolation=cv2.INTER_AREA)
                    _enh, _names, _ = semantic_enhance(_sk, _bgr, strength=sem_strength)
                    enhanced_variants.append(_enh)
                    all_names.extend(_names)
                variants = enhanced_variants
                # Deduplicate while preserving order
                _seen: set = set()
                for _n in all_names:
                    if _n not in _seen:
                        _seen.add(_n)
                        detected_names.append(_n)
            except Exception as _sem_err:
                st.warning(f"⚠️ Semantic enhancement skipped: {_sem_err}")

        elapsed = time.time() - t0
        _prog.progress(100, text=f"✅ Done in {elapsed:.1f}s!")

        st.session_state["variants"]        = variants
        st.session_state["sketch_pil"]      = sketch_pil
        st.session_state["elapsed"]         = elapsed
        st.session_state["img_id"]          = uploaded.file_id
        st.session_state["detected_names"]  = detected_names
        _prog.empty()

    except TimeoutError:
        _prog.empty(); _tick.empty()
        st.error(
            f"⏱️ Timed out after {infer_timeout}s at **{max_res} px**.  \n"
            "Check that your GPU drivers and CUDA are installed correctly, "
            "or try a lower resolution."
        )
    except Exception as exc:
        _prog.empty(); _tick.empty()
        st.error(f"❌ Inference failed: {exc}")
        st.exception(exc)

# ── show results ──────────────────────────────────────────────────────────────
same_image = (
    "img_id" in st.session_state
    and uploaded is not None
    and st.session_state["img_id"] == uploaded.file_id
)

if same_image and "variants" in st.session_state:
    variants: list     = st.session_state["variants"]
    elapsed:  float    = st.session_state["elapsed"]
    s_pil:    Image.Image = st.session_state["sketch_pil"]

    st.divider()
    st.markdown(
        f'<div class="section-label">✨ {len(variants)} Colorized Variants '
        f'<span style="color:#475569;font-style:italic;font-size:.7rem;"> — {elapsed:.1f} s</span></div>',
        unsafe_allow_html=True,
    )

    # Detected objects
    _obj_names = st.session_state.get("detected_names", [])
    if _obj_names:
        _badges = " ".join(
            f'<span class="badge badge-green">{n}</span>' for n in _obj_names
        )
        st.markdown(
            f'<div style="margin:.35rem 0 .9rem">'
            f'<span style="color:#64748b;font-size:.78rem;margin-right:.45rem">🔍 Detected objects:</span>'
            f'{_badges}</div>',
            unsafe_allow_html=True,
        )

    # 3-column grid
    cols = st.columns(3)
    for i, bgr in enumerate(variants):
        with cols[i % 3]:
            st.image(bgr_to_pil(bgr), width="stretch")
            st.markdown(f'<div class="var-cap">Variant {i+1}</div>', unsafe_allow_html=True)

    st.divider()

    # ── download row ────────────────────────────────────────────────────────
    dc1, dc2, dc3 = st.columns(3)

    with dc1:
        st.download_button(
            "⬇️  Best Variant (PNG)",
            data=to_bytes(bgr_to_pil(variants[0])),
            file_name="colorized_best.png",
            mime="image/png",
            width="stretch",
        )
    with dc2:
        st.download_button(
            "📦  All Variants (ZIP)",
            data=make_zip(variants, s_pil),
            file_name="colorized_variants.zip",
            mime="application/zip",
            width="stretch",
        )
    with dc3:
        gray_bgr = cv2.cvtColor(np.array(s_pil.convert("L")), cv2.COLOR_GRAY2BGR)
        strip    = bgr_to_pil(np.hstack([gray_bgr] + variants))
        st.download_button(
            "🎞  Contact Sheet (PNG)",
            data=to_bytes(strip),
            file_name="colorized_strip.png",
            mime="image/png",
            width="stretch",
        )
