"""
Semantic-aware colour enhancement for sketch colourisation.

Pipeline:
  1. Global colour grading  (CLAHE + vibrance + S-curve + warm-cool grade)
  2. Sketch region segmentation via connected components
  3. Rule-based semantic classification per region
     (uses: y-position, shape, area, model colour hint, line density)
  4. HSV-preserving palette blend per detected region
  5. Sketch-line preservation + mild sharpening
"""

import cv2
import numpy as np

# ── Curated real-life colour palettes  (BGR for OpenCV) ──────────────────────
# format: {class_key: [(B, G, R), ...]}   (first entry = primary)
PALETTES: dict = {
    # Sky
    "sky_day":       [(235, 206, 135), (215, 190, 110)],   # clear blue
    "sky_overcast":  [(215, 210, 205), (200, 195, 190)],   # cloudy
    "sky_sunset":    [( 75,  95, 255), ( 55,  70, 230)],   # orange-red
    "cloud":         [(250, 250, 252), (238, 242, 248)],   # white cloud

    # Mountains / terrain
    "mountain":      [(118, 112, 100), ( 95,  88,  78)],   # rocky grey
    "mountain_far":  [(180, 178, 175), (162, 160, 158)],   # hazy distant
    "snow":          [(255, 252, 248), (248, 250, 255)],   # snow / ice

    # Vegetation
    "tree":          [( 25,  78,  22), ( 18,  62,  15)],   # dark forest
    "tree_bright":   [( 55, 125,  42), ( 78, 148,  58)],   # bright foliage
    "grass":         [( 65, 155,  60), ( 82, 175,  75)],   # lawn
    "bush":          [( 42, 105,  30), ( 32,  85,  22)],   # shrub

    # Flowers / petals
    "petal_pink":    [(193, 182, 255), (215, 195, 255)],   # sakura / rose
    "petal_white":   [(252, 252, 255), (244, 246, 250)],   # white flower
    "petal_red":     [( 22,  25, 215), ( 15,  18, 195)],   # red rose
    "petal_yellow":  [(  0, 215, 255), (  0, 195, 235)],   # sunflower / daisy
    "petal_purple":  [(192,  78, 178), (172,  60, 158)],   # lavender / violet
    "petal_orange":  [( 15, 128, 248), ( 10, 110, 225)],   # marigold / poppy

    # Architecture
    "wall":          [(155, 152, 148), (172, 168, 158)],   # plaster / concrete
    "wall_brick":    [( 52,  65, 142), ( 42,  55, 122)],   # red brick
    "wall_wood":     [( 48,  92, 132), ( 38,  78, 115)],   # wooden wall
    "roof":          [( 42,  58, 115), ( 35,  48, 100)],   # terracotta / slate
    "roof_tile":     [( 35,  72, 155), ( 28,  62, 138)],   # clay tile
    "window":        [(195, 182, 145), (215, 198, 162)],   # warm glass
    "door":          [( 28,  50, 100), ( 22,  42,  85)],   # dark wooden door

    # Water
    "water":         [(168, 128,  52), (142, 105,  40)],   # river / lake
    "water_deep":    [(138,  95,  28), (108,  72,  18)],   # deep water
    "water_shallow": [(198, 162,  88), (178, 145,  72)],   # shallow / pond

    # Ground
    "soil":          [( 60,  98, 145), ( 48,  82, 122)],   # earth brown
    "sand":          [(112, 172, 210), (102, 158, 192)],   # beach sand
    "rock":          [(135, 128, 120), (115, 108, 100)],   # stone
    "road":          [(105, 105, 105), ( 85,  85,  85)],   # asphalt
}

DISPLAY_NAMES: dict = {
    "sky_day":       "☀️ Blue Sky",
    "sky_overcast":  "🌥️ Overcast Sky",
    "sky_sunset":    "🌅 Sunset Sky",
    "cloud":         "☁️ Clouds",
    "mountain":      "🏔️ Mountains",
    "mountain_far":  "🏔️ Distant Mountains",
    "snow":          "❄️ Snow",
    "tree":          "🌲 Forest",
    "tree_bright":   "🌳 Bright Foliage",
    "grass":         "🌿 Grass",
    "bush":          "🌱 Bushes",
    "petal_pink":    "🌸 Pink Petals",
    "petal_white":   "🌼 White Petals",
    "petal_red":     "🌹 Red Flowers",
    "petal_yellow":  "🌻 Yellow Flowers",
    "petal_purple":  "💐 Purple Flowers",
    "petal_orange":  "🏵️ Orange Flowers",
    "wall":          "🏠 Building Wall",
    "wall_brick":    "🧱 Brick Wall",
    "wall_wood":     "🪵 Wooden Wall",
    "roof":          "🏠 Roof",
    "roof_tile":     "🏠 Tiled Roof",
    "window":        "🪟 Window",
    "door":          "🚪 Door",
    "water":         "🌊 Water",
    "water_deep":    "🌊 Deep Water",
    "water_shallow": "💧 Shallow Water",
    "soil":          "🟫 Soil",
    "sand":          "🏖️ Sand",
    "rock":          "🪨 Stone",
    "road":          "🛣️ Road",
}


# ── Colour grading ────────────────────────────────────────────────────────────

def enhance_color_grading(bgr: np.ndarray) -> np.ndarray:
    """
    Apply cinematic colour grading for realism:
      1. CLAHE on L-channel (local contrast)
      2. Vibrance  – selective saturation boost (less-saturated pixels boosted more)
      3. Gentle S-curve via LUT
      4. Warm highlights + cool shadows
    """
    # 1. CLAHE in LAB
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR).astype(np.float32)

    # 2. Vibrance
    hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[:, :, 1]
    factor = 1.0 + 0.55 * (1.0 - s / 255.0)   # low-sat pixels boosted more
    hsv[:, :, 1] = np.clip(s * factor, 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    # 3. S-curve LUT
    x = np.arange(256, dtype=np.float32) / 255.0
    y = x + 0.12 * np.sin(np.pi * x) * (1.0 - x) * x * 4.0
    lut = np.clip(y * 255, 0, 255).astype(np.uint8)
    img = cv2.LUT(img.astype(np.uint8), lut).astype(np.float32)

    # 4. Warm highlights / cool shadows
    brightness = img.mean(axis=2, keepdims=True) / 255.0
    img[:, :, 2:3] = np.clip(img[:, :, 2:3] + 10.0 * brightness,       0, 255)  # warm R
    img[:, :, 0:1] = np.clip(img[:, :, 0:1] +  8.0 * (1.0 - brightness), 0, 255)  # cool B

    return img.astype(np.uint8)


# ── Region segmentation ───────────────────────────────────────────────────────

def find_regions(sketch_gray: np.ndarray, min_area: int = 300) -> list:
    """
    Find white fill-zones between sketch lines using connected components.

    sketch_gray: uint8 single-channel  (dark lines, light fill regions)

    Returns list of dicts: {mask, area, cx, cy, bh, bw, aspect, label}
    """
    h, w = sketch_gray.shape[:2]

    # White = fill region; Black = sketch line
    _, binary = cv2.threshold(sketch_gray, 180, 255, cv2.THRESH_BINARY)

    # Erode white regions slightly to close thin gaps between lines,
    # preventing adjacent regions from bleeding together.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.erode(binary, k, iterations=1)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)

    regions = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bh_px = stats[i, cv2.CC_STAT_HEIGHT]
        bw_px = stats[i, cv2.CC_STAT_WIDTH]
        regions.append({
            "mask":   (labels == i).astype(np.uint8),
            "area":   area,
            "cx":     centroids[i][0] / w,     # 0=left, 1=right
            "cy":     centroids[i][1] / h,     # 0=top,  1=bottom
            "bh":     bh_px / h,               # normalised bbox height
            "bw":     bw_px / w,               # normalised bbox width
            "aspect": bh_px / max(bw_px, 1),
            "label":  i,
        })
    return regions


# ── Colour-family helper ──────────────────────────────────────────────────────

def _hue_family(hue: int, sat: int, val: int) -> str:
    """Coarse colour family from OpenCV HSV (H: 0-179, S/V: 0-255)."""
    if sat < 30:
        return "white" if val > 215 else ("black" if val < 70 else "gray")
    if hue < 12 or hue > 168:   return "red"
    if hue < 22:                 return "orange"
    if hue < 38:                 return "yellow"
    if hue < 85:                 return "green"
    if hue < 105:                return "cyan"
    if hue < 135:                return "blue"
    if hue < 155:                return "purple"
    return "pink"


# ── Region classification ─────────────────────────────────────────────────────

def classify_region(region: dict, sketch: np.ndarray,
                    colorized: np.ndarray, img_h: int, img_w: int) -> tuple:
    """
    Classify a region into a semantic class.

    Features used:
      • cy / cx   – position in image
      • area      – normalised region area
      • bh / bw   – normalised bounding-box dims
      • aspect    – height / width
      • roundness – circularity (4π·A / P²)
      • colour    – mean HSV of model output in region
      • line_den  – sketch-line density inside region

    Returns (class_key: str, confidence: float)
    """
    mask   = region["mask"]
    cy     = region["cy"]
    bh     = region["bh"]
    bw     = region["bw"]
    asp    = region["aspect"]
    area   = region["area"] / (img_h * img_w + 1e-6)

    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return "unknown", 0.0

    # ── Model colour hint ──────────────────────────────────────────────────────
    region_bgr = colorized[ys, xs].astype(np.float32)
    mb = region_bgr[:, 0].mean()
    mg = region_bgr[:, 1].mean()
    mr = region_bgr[:, 2].mean()
    mean_u8 = np.array([[[mb, mg, mr]]], dtype=np.uint8)
    hsv_mean = cv2.cvtColor(mean_u8, cv2.COLOR_BGR2HSV)[0, 0]
    hue, sat, val = int(hsv_mean[0]), int(hsv_mean[1]), int(hsv_mean[2])
    cfam = _hue_family(hue, sat, val)

    # ── Roundness ─────────────────────────────────────────────────────────────
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        perim = max(cv2.arcLength(cnts[0], True), 1.0)
        roundness = (4.0 * np.pi * region["area"]) / (perim ** 2)
    else:
        roundness = 0.5

    # ── Sketch line density inside region ────────────────────────────────────
    line_density = float((sketch[ys, xs] < 120).mean())

    # ════════════════════════════════════════════════════════════════════════
    #  Classification rules  (ordered: sky → cloud/snow → mountain →
    #  water → vegetation → flowers → architecture → ground)
    # ════════════════════════════════════════════════════════════════════════

    # Sky: large, at top
    if cy < 0.32 and area > 0.04:
        if cfam in ("blue", "cyan"):              return "sky_day",      0.90
        if cfam in ("orange", "red", "pink"):     return "sky_sunset",   0.88
        if cfam in ("gray", "white"):             return "sky_overcast", 0.82
        return "sky_day", 0.75   # positional fallback

    # Small-medium bright region in upper half → cloud
    if cy < 0.55 and cfam in ("white", "gray") and val > 210 and area < 0.12:
        return "cloud", 0.80

    # Snow: very bright, very low saturation
    if val > 230 and sat < 22:
        return "snow", 0.80

    # Mountain: upper-to-middle area, large, not green/blue
    if 0.12 < cy < 0.68 and area > 0.015 and cfam in ("gray", "orange", "yellow", "white"):
        if asp > 0.7 or bh > 0.12:
            return "mountain", 0.78
        return "mountain_far", 0.65

    # Water: blue/cyan, wider-than-tall, in lower half
    if cfam in ("blue", "cyan") and cy > 0.32:
        if bw > bh:
            return "water_shallow" if val > 155 else "water",  0.82
        if area > 0.025:
            return "water_deep",  0.72

    # Vegetation — green family
    if cfam == "green":
        if cy < 0.60 and asp > 0.9:    return "tree",        0.84
        if cy < 0.65 and asp > 0.6:    return "tree_bright", 0.78
        if cy > 0.55:                  return "grass",       0.80
        return "bush", 0.70

    # Flowers / petals — small + round + colourful
    if area < 0.018 and roundness > 0.42:
        mapping = {"pink":   "petal_pink",   "red":    "petal_red",
                   "yellow": "petal_yellow", "purple": "petal_purple",
                   "orange": "petal_orange", "white":  "petal_white",
                   "gray":   "petal_white"}
        if cfam in mapping:
            return mapping[cfam], 0.78

    # Architecture ─────────────────────────────────────────────────────────────

    # Roof: upper-middle, warm/dark, tall or wide
    if 0.12 < cy < 0.58 and cfam in ("red", "orange") and val < 155:
        return "roof_tile" if sat > 80 else "roof",  0.72

    # Window: small rect, bright or blue, middle area
    if 0.20 < cy < 0.88 and area < 0.012 and asp < 2.2:
        if cfam in ("blue", "cyan", "white") and val > 145:
            return "window",  0.68

    # Door: tall-ish, dark warm, lower portion
    if 0.35 < cy < 0.90 and asp > 1.4 and area < 0.015:
        if cfam in ("red", "orange") or val < 110:
            return "door",    0.62

    # Building wall: medium area, neutral/warm, moderate line density
    if 0.18 < cy < 0.88 and line_density > 0.04:
        if cfam == "red" and sat > 55:   return "wall_brick", 0.70
        if cfam in ("gray", "orange", "yellow"):
            return "wall_wood" if val < 140 else "wall",  0.66

    # Ground ──────────────────────────────────────────────────────────────────
    if cy > 0.70:
        m = {"orange": "soil", "yellow": "sand", "gray": "rock",
             "green": "grass", "red": "soil"}
        if cfam in m: return m[cfam], 0.65
        return "soil", 0.50

    # Road: lower 40%, wide, gray
    if cy > 0.60 and cfam == "gray" and bw > 0.28:
        return "road",  0.60

    return "unknown", 0.0


# ── Palette application ───────────────────────────────────────────────────────

def apply_semantic_color(img: np.ndarray, mask: np.ndarray,
                         cls: str, strength: float = 0.55) -> np.ndarray:
    """
    Blend the primary palette colour for `cls` into `mask` pixels.

    Uses HSV blending:
      • Shifts Hue and Saturation toward palette target
      • Preserves Value (brightness/shading from model) for depth fidelity
      • Slight value lift for very dark areas
    """
    if cls not in PALETTES:
        return img

    target_bgr = np.array(PALETTES[cls][0], dtype=np.uint8).reshape(1, 1, 3)
    target_hsv = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2HSV)[0, 0].astype(np.float32)

    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return img

    result  = img.copy()
    px_bgr  = img[ys, xs].astype(np.uint8).reshape(-1, 1, 3)
    px_hsv  = cv2.cvtColor(px_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)

    # Hue interpolation with circular wrap
    h_diff = target_hsv[0] - px_hsv[:, 0]
    h_diff = np.where(h_diff >  90, h_diff - 180, h_diff)
    h_diff = np.where(h_diff < -90, h_diff + 180, h_diff)

    blended       = px_hsv.copy()
    blended[:, 0] = np.clip(px_hsv[:, 0] + h_diff * strength,                      0, 179)
    blended[:, 1] = np.clip(px_hsv[:, 1] * (1.0 - strength) + target_hsv[1] * strength, 0, 255)
    # Lift very dark areas slightly so colours read
    dark_lift     = np.clip((90.0 - px_hsv[:, 2]) * 0.18 * strength, 0, 22)
    blended[:, 2] = np.clip(px_hsv[:, 2] + dark_lift,                               0, 255)

    blended_bgr = cv2.cvtColor(
        blended.astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_HSV2BGR
    ).reshape(-1, 3)

    result[ys, xs] = blended_bgr
    return result


# ── Main entry point ──────────────────────────────────────────────────────────

def semantic_enhance(sketch_gray: np.ndarray,
                     colorized_bgr: np.ndarray,
                     strength: float = 0.55):
    """
    Full semantic enhancement pipeline.

    Args:
        sketch_gray   : uint8 single-channel sketch (dark lines, light fill)
        colorized_bgr : uint8 BGR image from model (same spatial size)
        strength      : palette blend strength [0.20 – 0.90]

    Returns:
        enhanced_bgr   : uint8 BGR enhanced image
        detected_names : list of unique human-readable class names (emoji + text)
        region_info    : list of (class_key, confidence, pixel_area) tuples
    """
    img_h, img_w = sketch_gray.shape[:2]

    # ── 1. Global colour grading ──────────────────────────────────────────────
    result = enhance_color_grading(colorized_bgr)

    # ── 2. Find fill regions ──────────────────────────────────────────────────
    min_area = max(250, int(0.0008 * img_h * img_w))
    regions  = find_regions(sketch_gray, min_area=min_area)

    # ── 3. Classify + recolour ────────────────────────────────────────────────
    region_info      = []
    detected_classes = []

    for reg in regions:
        cls, conf = classify_region(reg, sketch_gray, result, img_h, img_w)
        if cls == "unknown" or conf < 0.60:
            continue
        result = apply_semantic_color(result, reg["mask"], cls, strength=strength)
        detected_classes.append(cls)
        region_info.append((cls, float(conf), int(reg["area"])))

    # ── 4. Preserve sketch-line darkness ─────────────────────────────────────
    line_mask = (sketch_gray < 100).astype(np.float32)[:, :, np.newaxis]
    result = np.clip(
        result.astype(np.float32) * (1.0 - line_mask * 0.65),
        0, 255
    ).astype(np.uint8)

    # ── 5. Mild sharpening for crispness ─────────────────────────────────────
    kernel = np.array([[ 0,  -0.4,  0],
                        [-0.4,  2.6, -0.4],
                        [ 0,  -0.4,  0]], dtype=np.float32)
    result = np.clip(cv2.filter2D(result, -1, kernel), 0, 255).astype(np.uint8)

    # Deduplicate preserving order
    seen, unique_classes = set(), []
    for c in detected_classes:
        if c not in seen:
            seen.add(c)
            unique_classes.append(c)

    detected_names = [DISPLAY_NAMES.get(c, c) for c in unique_classes]
    return result, detected_names, region_info
