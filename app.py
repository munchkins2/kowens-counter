import html
import io
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from inference_sdk import InferenceHTTPClient

# ---------- Detection settings (automatic, no sliders) ----------
CONF_THRESHOLD = 0.5      # raise if false coins appear, lower if coins are missed
OVERLAP_THRESHOLD = 0.5   # lower if one coin gets counted twice
INSIDE_THRESHOLD = 0.7    # drop a box that sits mostly inside a more confident box
MAX_SIDE = 1600           # photos are shrunk to this size before detection
TILES = 1                 # 1 = whole photo in one call, 2 = 2x2 tiles (4 calls), 3 = 3x3 (9 calls)
TILE_OVERLAP = 0.2        # how much neighbouring tiles overlap

VALUES = {
    "1_old": 1, "1_new": 1,
    "5_old": 5, "5_new": 5,
    "10_old": 10, "10_new": 10,
}

API_KEY = st.secrets["ROBOFLOW_API_KEY"]
MODEL_ID = st.secrets["MODEL_ID"]

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY,
)

st.set_page_config(page_title="Kowens Counter", layout="centered")

from urllib.parse import quote

DROP_ICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<defs><radialGradient id='g' cx='35%' cy='30%'><stop offset='0' stop-color='#fbe6a2'/>"
    "<stop offset='1' stop-color='#c99b3a'/></radialGradient></defs>"
    "<circle cx='32' cy='32' r='30' fill='#a9781f'/><circle cx='32' cy='32' r='26' fill='url(#g)'/>"
    "<circle cx='32' cy='32' r='19' fill='none' stroke='#a9781f' stroke-width='2'/>"
    "<path d='M32 21v22M21 32h22' stroke='#a9781f' stroke-width='3.5' stroke-linecap='round'/></svg>"
)
DROP_ICON = "data:image/svg+xml," + quote(DROP_ICON_SVG, safe="")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bagel+Fat+One&family=DM+Sans:wght@400;500;600&display=swap');

:root {
  --paper: #F2F4F0;
  --ink: #14201C;
  --forest: #1F4D43;
  --brass: #C79A3B;
  --white: #FFFFFF;
  --line: #D5DBD3;
  --muted: #5E6B66;
  --display: 'Bagel Fat One', 'Fredoka', 'Arial Rounded MT Bold', sans-serif;
}

/* body font: set on text elements only, so icon fonts keep working */
.stApp, .stApp p, .stApp label, .stApp small, .stApp button { font-family: 'DM Sans', sans-serif; }
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }

.stApp {
  background-color: var(--paper);
  background-image: radial-gradient(circle at 1px 1px, rgba(31, 77, 67, 0.10) 1.2px, transparent 0);
  background-size: 24px 24px;
  color: var(--ink);
}

/* big faint coin rings in the corners */
.stApp::before, .stApp::after {
  content: ""; position: fixed; border-radius: 50%; pointer-events: none; z-index: 0;
}
.stApp::before {
  width: 380px; height: 380px; right: -150px; top: -150px;
  border: 30px solid rgba(199, 154, 59, 0.16);
  box-shadow: inset 0 0 0 14px rgba(199, 154, 59, 0.09);
}
.stApp::after {
  width: 300px; height: 300px; left: -120px; bottom: -120px;
  border: 26px solid rgba(31, 77, 67, 0.12);
  box-shadow: inset 0 0 0 12px rgba(31, 77, 67, 0.07);
}
[data-testid="stMain"], .block-container { position: relative; z-index: 1; }

#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }

.block-container { max-width: 620px; padding-top: 3rem; padding-bottom: 4rem; }

/* coins */
.coin {
  --s: 84px;
  position: relative; flex: none; display: grid; place-items: center;
  width: var(--s); height: var(--s); border-radius: 50%;
  background: repeating-conic-gradient(var(--e1) 0 3deg, var(--e2) 3deg 6deg);
  box-shadow: 0 10px 22px rgba(20, 32, 28, 0.22), inset 0 0 0 2px rgba(0, 0, 0, 0.08);
}
.coin::before {
  content: ""; position: absolute; inset: calc(var(--s) * 0.09); border-radius: 50%;
  background: var(--face);
  box-shadow: inset 0 0 0 calc(var(--s) * 0.025) var(--rim), inset 0 2px 6px rgba(255, 255, 255, 0.5);
}
.coin span {
  position: relative; font-family: var(--display); color: var(--txt);
  font-size: calc(var(--s) * 0.4); line-height: 1;
}
.coin.silver { --e1: #9AA5A1; --e2: #D3D9D6; --face: radial-gradient(circle at 35% 30%, #FBFCFB, #C3CBC7 72%); --rim: #9AA5A1; --txt: #44514C; }
.coin.gold { --e1: #A9781F; --e2: #DCB55A; --face: radial-gradient(circle at 35% 30%, #FBE6A2, #C99B3A 72%); --rim: #A9781F; --txt: #6B4A0C; }
.coin.bi { --e1: #9AA5A1; --e2: #D3D9D6; --face: radial-gradient(circle at 35% 30%, #FBE6A2, #C99B3A 72%); --rim: #9AA5A1; --txt: #6B4A0C; }
.coin.bi::before { inset: calc(var(--s) * 0.2); }
.coin.mini { --s: 26px; box-shadow: none; }
.coin.mini span { display: none; }

/* hero */
.hero { text-align: center; margin-bottom: 1.75rem; }
.coins { display: flex; justify-content: center; align-items: flex-end; margin-bottom: 1.4rem; }
.coins .c1 { --s: 74px; transform: rotate(-12deg); margin-right: -12px; }
.coins .c2 { --s: 88px; transform: translateY(-8px); z-index: 2; }
.coins .c3 { --s: 80px; transform: rotate(10deg); margin-left: -12px; }
.hero h1 {
  font-family: var(--display); font-weight: 400; font-size: 3.6rem; line-height: 1;
  letter-spacing: 0.005em; margin: 0; padding: 0; color: var(--forest);
  text-shadow: 3px 3px 0 var(--brass);
}
.hero p { margin: 0.9rem 0 0; font-size: 1.1rem; color: var(--muted); }

/* source switch */
[data-testid="stSegmentedControl"] { justify-content: center; margin-bottom: 0.75rem; }

/* upload box */
[data-testid="stFileUploaderDropzone"] {
  flex-direction: column; justify-content: center; align-items: center; gap: 0.5rem;
  text-align: center; border: 2.5px dashed var(--forest); border-radius: 28px;
  padding: 7rem 1.5rem 2.25rem;
  background: #FFFFFF url("__DROP__") no-repeat center 2rem / 64px;
  transition: background-color 0.15s ease, border-color 0.15s ease;
}
[data-testid="stFileUploaderDropzone"]:hover { background-color: #F4F8F5; border-color: var(--brass); }
[data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
[data-testid="stFileUploaderDropzone"]::before {
  content: "Drop your coin photo here"; order: 0;
  font-family: var(--display); font-size: 1.55rem; color: var(--forest);
}
[data-testid="stFileUploaderDropzone"]::after {
  content: "JPG or PNG"; order: 1; font-size: 0.95rem; color: var(--muted); margin-bottom: 0.6rem;
}
[data-testid="stFileUploaderDropzone"] button {
  order: 2; border-radius: 999px; background: var(--forest); color: var(--white);
  border: none; padding: 0.55rem 1.6rem;
}
[data-testid="stFileUploaderDropzone"] button:hover { background: var(--ink); color: var(--white); }

[data-testid="stCameraInput"] > div { border-radius: 28px; overflow: hidden; }
[data-testid="stImage"] img { border-radius: 22px; }

/* result */
.total {
  position: relative; overflow: hidden;
  background: var(--forest); color: var(--white);
  border-radius: 28px; padding: 1.75rem 2rem; margin: 1.5rem 0 1rem;
}
.total::after {
  content: ""; position: absolute; right: -46px; top: -46px; width: 190px; height: 190px;
  border-radius: 50%; border: 18px solid rgba(199, 154, 59, 0.38);
  box-shadow: inset 0 0 0 10px rgba(199, 154, 59, 0.16);
}
.total .label { font-size: 1rem; opacity: 0.75; }
.total .value { font-family: var(--display); font-size: 5rem; line-height: 1.05; margin: 0.15rem 0; }
.total .count { font-size: 1rem; color: var(--brass); font-weight: 600; }

.rows { background: var(--white); border-radius: 22px; padding: 0.4rem 1.5rem; margin-top: 1rem; }
.row { display: flex; align-items: center; justify-content: space-between; padding: 0.85rem 0; border-bottom: 1px solid var(--line); }
.row:last-child { border-bottom: none; }
.row .left { display: flex; align-items: center; gap: 0.75rem; }
.row .name { font-weight: 600; font-size: 1.05rem; }
.row .qty { color: var(--muted); font-weight: 500; }
.row .sub { font-family: var(--display); font-size: 1.25rem; color: var(--forest); }

.empty { background: var(--white); border-radius: 22px; padding: 1.5rem; text-align: center; color: var(--muted); }
</style>
""".replace("__DROP__", DROP_ICON)
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=Bagel+Fat+One&family=DM+Sans:wght@400;500;600&display=swap" rel="stylesheet">',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><div class="coins">'
    '<div class="coin silver c1"><span>1</span></div>'
    '<div class="coin gold c2"><span>5</span></div>'
    '<div class="coin bi c3"><span>10</span></div>'
    '</div><h1>Kowens Counter</h1><p>Let’s count your coins!</p></div>',
    unsafe_allow_html=True,
)


# ---------- Helpers ----------
def iou(a, b):
    ax0, ay0 = a["x"] - a["width"] / 2, a["y"] - a["height"] / 2
    ax1, ay1 = a["x"] + a["width"] / 2, a["y"] + a["height"] / 2
    bx0, by0 = b["x"] - b["width"] / 2, b["y"] - b["height"] / 2
    bx1, by1 = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    smaller = min(a["width"] * a["height"], b["width"] * b["height"])
    iou_value = inter / union if union else 0
    inside_value = inter / smaller if smaller else 0
    return iou_value, inside_value


def dedupe(preds, overlap):
    """Keep the most confident box per coin, even if classes differ."""
    kept = []
    for p in sorted(preds, key=lambda q: q["confidence"], reverse=True):
        duplicate = False
        for k in kept:
            iou_value, inside_value = iou(p, k)
            if iou_value >= overlap or inside_value >= INSIDE_THRESHOLD:
                duplicate = True
                break
        if not duplicate:
            kept.append(p)
    return kept


def tile_boxes(w, h, n, overlap):
    tw, th = w / n, h / n
    ox, oy = tw * overlap, th * overlap
    boxes = []
    for i in range(n):
        for j in range(n):
            boxes.append((
                max(0, int(i * tw - ox)), max(0, int(j * th - oy)),
                min(w, int((i + 1) * tw + ox)), min(h, int((j + 1) * th + oy)),
            ))
    return boxes


@st.cache_data(show_spinner=False)
def detect(image_bytes: bytes, tiles: int):
    """Run the model once per photo (cached, so reruns do not use extra credits)."""
    image = Image.open(io.BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))

    if tiles <= 1:
        result = client.infer(image, model_id=MODEL_ID)
        return image, result["predictions"]

    W, H = image.size
    edge = 4
    preds = []
    for (x0, y0, x1, y1) in tile_boxes(W, H, tiles, TILE_OVERLAP):
        crop = image.crop((x0, y0, x1, y1))
        res = client.infer(crop, model_id=MODEL_ID)
        for p in res["predictions"]:
            left, right = p["x"] - p["width"] / 2, p["x"] + p["width"] / 2
            top, bottom = p["y"] - p["height"] / 2, p["y"] + p["height"] / 2
            # skip coins cut off by an inner tile edge (the neighbouring tile sees them whole)
            cut = (
                (left <= edge and x0 > 0) or (top <= edge and y0 > 0)
                or (right >= crop.width - edge and x1 < W)
                or (bottom >= crop.height - edge and y1 < H)
            )
            if cut:
                continue
            q = dict(p)
            q["x"] = p["x"] + x0
            q["y"] = p["y"] + y0
            preds.append(q)
    return image, preds


def get_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default(size=size)


def annotate(image, preds):
    out = image.copy()
    draw = ImageDraw.Draw(out)
    font = get_font(max(14, image.width // 38))
    line = max(3, image.width // 330)
    for p in preds:
        x0, y0 = p["x"] - p["width"] / 2, p["y"] - p["height"] / 2
        x1, y1 = p["x"] + p["width"] / 2, p["y"] + p["height"] / 2
        draw.rectangle([x0 - line, y0 - line, x1 + line, y1 + line], outline="white", width=line)
        draw.rectangle([x0, y0, x1, y1], outline="#1F4D43", width=line)
        label = p["class"].replace("_", " ")
        tb = draw.textbbox((x0, y0), label, font=font)
        draw.rectangle([tb[0] - 4, tb[1] - 3, tb[2] + 4, tb[3] + 3], fill="#1F4D43")
        draw.text((x0, y0), label, fill="white", font=font)
    return out


def value_of(label):
    """Works with class names like "5_new" and with plain "5"."""
    if label in VALUES:
        return VALUES[label]
    try:
        return int(label.split("_")[0])
    except ValueError:
        return 0


def nice_name(label):
    value, _, age = label.partition("_")
    return f"₱{value} {age}".strip()


# ---------- Input ----------
mode = st.segmented_control(
    "Photo source", ["Upload", "Camera"], default="Upload", label_visibility="collapsed"
)

if mode == "Camera":
    file = st.camera_input("Take a picture", label_visibility="collapsed")
else:
    file = st.file_uploader(
        "Upload a photo", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
    )

# ---------- Result ----------
if file is not None:
    dense = st.toggle("Dense pile mode (slower, less accurate for denominations)", value=False)

    with st.spinner("Counting..."):
        image, raw_preds = detect(file.getvalue(), 2 if dense else 1)

    preds = [p for p in raw_preds if p["confidence"] >= CONF_THRESHOLD]
    preds = dedupe(preds, OVERLAP_THRESHOLD)

    counts, total = {}, 0
    for p in preds:
        counts[p["class"]] = counts.get(p["class"], 0) + 1
        total += value_of(p["class"])

    n = len(preds)
    st.markdown(
        f'<div class="total"><div class="label">Total</div>'
        f'<div class="value">₱{total}</div>'
        f'<div class="count">{n} coin{"s" if n != 1 else ""}</div></div>',
        unsafe_allow_html=True,
    )

    st.image(annotate(image, preds))

    if counts:
        rows = ""
        kind = {1: "silver", 5: "gold", 10: "bi"}
        for label, c in sorted(counts.items(), key=lambda kv: (value_of(kv[0]), kv[0])):
            value = value_of(label)
            rows += (
                f'<div class="row"><div class="left"><div class="coin mini {kind.get(value, "gold")}"></div>'
                f'<span class="name">{html.escape(nice_name(label))}</span>'
                f'<span class="qty">× {c}</span></div>'
                f'<span class="sub">₱{c * value}</span></div>'
            )
        st.markdown(f'<div class="rows">{rows}</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="empty">No coins found. Try a closer photo with even lighting.</div>',
            unsafe_allow_html=True,
        )

    # Hidden debug view: open the app with ?debug=1 at the end of the address
    if st.query_params.get("debug"):
        with st.expander("Raw detections"):
            st.table([
                {"Class": p["class"], "Confidence": round(p["confidence"], 2),
                 "Width": round(p["width"]), "Height": round(p["height"])}
                for p in sorted(raw_preds, key=lambda q: q["confidence"], reverse=True)
            ])
