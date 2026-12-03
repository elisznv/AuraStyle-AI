import base64
import hashlib
import json
import os
import urllib.request
from collections import OrderedDict
from typing import Optional

import cv2
import joblib
import mediapipe as mp
import numpy as np
import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from model_trainer import train_and_save

app = FastAPI(title="AuraStyle AI — Персонален ИИ стилист")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Зареждане на собствения обучен ML модел
MODEL_PATH = "face_shape_model.joblib"
METRICS_PATH = "model_metrics.json"
if not os.path.exists(MODEL_PATH) or not os.path.exists(METRICS_PATH):
    shape_classifier, MODEL_METRICS = train_and_save(MODEL_PATH, METRICS_PATH)
else:
    shape_classifier = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        MODEL_METRICS = json.load(f)

# 2. Зареждане на MediaPipe FaceLandmarker (478 ключови точки по лицето)
LANDMARKER_PATH = "face_landmarker.task"
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
if not os.path.exists(LANDMARKER_PATH):
    print("Изтегляне на MediaPipe FaceLandmarker модела...")
    urllib.request.urlretrieve(LANDMARKER_URL, LANDMARKER_PATH)

base_options = python.BaseOptions(model_asset_path=LANDMARKER_PATH)
landmarker_options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1,
    min_face_detection_confidence=0.5,
)
face_detector = vision.FaceLandmarker.create_from_options(landmarker_options)

# 2.1. Зареждане на MediaPipe Hair Segmenter (сегментация на косата)
HAIR_SEG_PATH = "hair_segmenter.tflite"
HAIR_SEG_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/hair_segmenter/float32/latest/hair_segmenter.tflite"
)
hair_segmenter = None
try:
    if not os.path.exists(HAIR_SEG_PATH):
        print("Изтегляне на MediaPipe Hair Segmenter модела...")
        urllib.request.urlretrieve(HAIR_SEG_URL, HAIR_SEG_PATH)
    hair_base_options = python.BaseOptions(model_asset_path=HAIR_SEG_PATH)
    hair_options = vision.ImageSegmenterOptions(
        base_options=hair_base_options,
        output_category_mask=True,
        output_confidence_masks=True,
    )
    hair_segmenter = vision.ImageSegmenter.create_from_options(hair_options)
except Exception as e:
    print(f"Предупреждение: Hair Segmenter не можа да се зареди ({e}).")

# 3. Локална векторна RAG система (TF-IDF + Cosine Similarity)
KB_PATH = os.path.join("knowledge_base", "hairstyles.json")
with open(KB_PATH, "r", encoding="utf-8") as f:
    HAIRSTYLES_DB = json.load(f)

vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
DB_TEXTS = [
    f"{h['name']} {' '.join(h['face_shapes'])} {h['length']} {' '.join(h['textures'])} {h['why']}"
    for h in HAIRSTYLES_DB
]
DB_MATRIX = vectorizer.fit_transform(DB_TEXTS)

# Палитра цветове за виртуално боядисване
HAIR_COLORS = {
    "honey_blonde": {"name": "Медено русо", "hex": "#D6A85A", "undertone": "топъл", "en": "honey blonde"},
    "caramel": {"name": "Златист карамел", "hex": "#A86B32", "undertone": "топъл", "en": "golden caramel brown"},
    "warm_chocolate": {"name": "Топъл шоколад", "hex": "#5C341E", "undertone": "топъл", "en": "warm chocolate brown"},
    "copper_ginger": {"name": "Медно рижаво", "hex": "#B84A27", "undertone": "топъл", "en": "copper ginger auburn"},
    "ash_blonde": {"name": "Пепеляво русо", "hex": "#C4B9A8", "undertone": "студен", "en": "ash blonde"},
    "cool_espresso": {"name": "Студено еспресо", "hex": "#2B211E", "undertone": "студен", "en": "cool dark espresso brown"},
    "platinum": {"name": "Платинено русо", "hex": "#E3DFD7", "undertone": "студен", "en": "platinum icy blonde"},
    "cherry_burgundy": {"name": "Вишнево бургунди", "hex": "#6B1D2F", "undertone": "студен", "en": "deep cherry burgundy"},
    "chestnut": {"name": "Натурално кестеняво", "hex": "#6E4730", "undertone": "неутрален", "en": "natural chestnut brown"},
}

# Контур на лицевия овал в MediaPipe
FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]

SESSION_LENGTH_CACHE: OrderedDict[str, str] = OrderedDict()


def remember_length(img_bytes: bytes, length: str) -> None:
    digest = hashlib.sha256(img_bytes).hexdigest()[:16]
    SESSION_LENGTH_CACHE[digest] = length
    SESSION_LENGTH_CACHE.move_to_end(digest)
    if len(SESSION_LENGTH_CACHE) > 24:
        SESSION_LENGTH_CACHE.popitem(last=False)


def recall_length(img_bytes: bytes, fallback: str = "средна") -> str:
    digest = hashlib.sha256(img_bytes).hexdigest()[:16]
    return SESSION_LENGTH_CACHE.get(digest, fallback)


def euclidean_dist(p1, p2) -> float:
    return float(np.linalg.norm(np.array(p1, dtype=float) - np.array(p2, dtype=float)))


def encode_image_b64(img_bgr: np.ndarray) -> str:
    _, buffer = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")


def try_generative_ai_hairstyle(
    img_bgr: np.ndarray,
    color_id: str,
    texture: str,
    length: str,
) -> Optional[np.ndarray]:
    """
    Опционален фотореалистичен генеративен режим (Flux Kontext),
    ако е зададен FAL_KEY в средата.
    """
    fal_key = os.getenv("FAL_KEY", "").strip()
    if not fal_key:
        return None

    tex_en = {"права": "sleek straight", "вълниста": "soft beachy wavy", "къдрава": "voluminous defined curly"}.get(
        texture, "natural"
    )
    len_en = {
        "къса": "short chin-length layered bob / textured pixie haircut",
        "средна": "shoulder-length collarbone haircut",
        "дълга": "long flowing hair past the shoulders",
    }.get(length, "medium length hair")
    col_en = HAIR_COLORS.get(color_id, {}).get("en", "natural brown")

    prompt = (
        f"Change only the person's hairstyle to {len_en} with {tex_en} texture and {col_en} hair color. "
        f"Keep the exact same face, facial expression, skin texture, neck, clothing, lighting, and background completely unchanged."
    )

    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    data_uri = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

    try:
        res = requests.post(
            "https://fal.run/fal-ai/flux-pro/kontext",
            headers={"Authorization": f"Key {fal_key}", "Content-Type": "application/json"},
            json={"prompt": prompt, "image_url": data_uri, "guidance_scale": 3.5},
            timeout=35,
        )
        if res.status_code == 200:
            img_url = res.json().get("images", [{}])[0].get("url")
            if img_url:
                img_bytes = requests.get(img_url, timeout=20).content
                out = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
                if out is not None:
                    return cv2.resize(out, (img_bgr.shape[1], img_bgr.shape[0]))
    except Exception:
        pass
    return None


def get_face_geometry(img_rgb: np.ndarray, h: int, w: int) -> dict:
    """Извлича защитна маска за лицето и анатомични координати."""
    face_mask = np.zeros((h, w), dtype=np.float32)
    core_mask = np.zeros((h, w), dtype=np.float32)
    info = {
        "face_mask": face_mask,
        "core_face_mask": core_mask,
        "nose_x": w // 2,
        "forehead_y": int(h * 0.22),
        "chin_y": int(h * 0.55),
        "ear_y": int(h * 0.38),
    }
    try:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        detection = face_detector.detect(mp_image)
        if detection.face_landmarks:
            lm = detection.face_landmarks[0]
            info["nose_x"] = int(lm[1].x * w)
            info["forehead_y"] = int(lm[10].y * h)
            info["chin_y"] = int(lm[152].y * h)
            info["ear_y"] = int(((lm[234].y + lm[454].y) * 0.5) * h)
            pts = np.array(
                [[int(lm[idx].x * w), int(lm[idx].y * h)] for idx in FACE_OVAL_INDICES],
                dtype=np.int32,
            )
            cv2.fillPoly(face_mask, [pts], 1.0)
            info["face_mask"] = cv2.GaussianBlur(face_mask, (9, 9), 0)

            center = np.mean(pts, axis=0)
            inner_pts = np.round(center + (pts - center) * 0.91).astype(np.int32)
            cv2.fillPoly(core_mask, [inner_pts], 1.0)
            info["core_face_mask"] = cv2.GaussianBlur(core_mask, (11, 11), 0)
    except Exception:
        pass
    return info


def lic_hair_strands(
    vx: np.ndarray,
    vy: np.ndarray,
    h: int,
    w: int,
    steps: int = 8,
    step_px: float = 1.45,
    seed: int = 42,
) -> np.ndarray:
    """Line Integral Convolution (LIC) по 2D векторното поле на косъма (vx, vy)."""
    rng = np.random.default_rng(seed)
    noise_fine = rng.standard_normal((h, w)).astype(np.float32)
    noise_med = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (3, 3), 0.85)
    noise = 0.65 * noise_fine + 0.35 * noise_med

    grid_y, grid_x = np.indices((h, w), dtype=np.float32)
    acc = noise.copy()
    weight_sum = 1.0

    for direction in (1.0, -1.0):
        cx, cy = grid_x.copy(), grid_y.copy()
        for s in range(1, steps + 1):
            w_step = np.exp(-0.5 * (s / (steps * 0.60)) ** 2)
            fx = cv2.remap(vx, cx, cy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            fy = cv2.remap(vy, cx, cy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            cx = np.clip(cx + direction * fx * step_px, 0, w - 1)
            cy = np.clip(cy + direction * fy * step_px, 0, h - 1)
            sampled = cv2.remap(noise, cx, cy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            acc += w_step * sampled
            weight_sum += w_step

    lic = acc / weight_sum
    return (lic - np.mean(lic)) / (np.std(lic) + 1e-6)


def directional_smooth_1d(
    field: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    steps: int = 7,
    step_px: float = 1.8,
) -> np.ndarray:
    """1D анизотропно изглаждане строго ПО ПОСОКА на косъма (vx, vy)."""
    h, w = field.shape[:2]
    grid_y, grid_x = np.indices((h, w), dtype=np.float32)
    acc = field.copy()
    weight_sum = 1.0

    for direction in (1.0, -1.0):
        cx, cy = grid_x.copy(), grid_y.copy()
        for s in range(1, steps + 1):
            w_step = np.exp(-0.5 * (s / (steps * 0.62)) ** 2)
            fx = cv2.remap(vx, cx, cy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            fy = cv2.remap(vy, cx, cy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            cx = np.clip(cx + direction * fx * step_px, 0, w - 1)
            cy = np.clip(cy + direction * fy * step_px, 0, h - 1)
            sampled = cv2.remap(field, cx, cy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            acc += w_step * sampled
            weight_sum += w_step

    return acc / weight_sum


def extrapolate_hair_sharp(img_bgr: np.ndarray, binary_hair: np.ndarray) -> np.ndarray:
    """Запълва буферната зона около косата с най-близките вътрешни пиксели без размазване."""
    eroded = cv2.erode(binary_hair, np.ones((3, 3), np.uint8), iterations=1)
    core = eroded if np.any(eroded > 0) else binary_hair
    inv = (core == 0).astype(np.uint8)
    if np.all(inv == 0) or np.all(inv == 1):
        return img_bgr.copy()
    _, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    hair_coords = np.argwhere(inv == 0)
    idx = np.clip(labels - 1, 0, len(hair_coords) - 1)
    nearest_yx = hair_coords[idx]
    return img_bgr[nearest_yx[:, :, 0], nearest_yx[:, :, 1]]


def clean_shortened_region(
    img_bgr: np.ndarray,
    orig_mask: np.ndarray,
    new_mask: np.ndarray,
    face_protect: np.ndarray,
    nose_x: int,
    chin_y: int,
    face_h: float,
    min_cut_y: float,
) -> np.ndarray:
    """
    Възстановява САМО зоната под новата линия на подстригване (grid_y >= min_cut_y),
    разделяйки врата от фона, така че никога да няма кафяви петна по фона или бели процепи до бузите.
    """
    h, w, _ = img_bgr.shape
    gy, gx = np.indices((h, w), dtype=np.float32)

    below_cut = gy >= (min_cut_y - 6.0)
    cut_away = (
        below_cut
        & (orig_mask > 0.16)
        & (new_mask < 0.25)
        & (face_protect < 0.30)
    ).astype(np.uint8)

    if np.sum(cut_away) < 20:
        return img_bgr.copy()

    cut_dil = cv2.dilate(cut_away, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
    cut_dil = (cut_dil > 0) & below_cut & (new_mask < 0.20) & (face_protect < 0.40)

    neck_half_w = face_h * 0.36
    is_neck_col = (np.abs(gx - nose_x) <= neck_half_w) & (gy >= chin_y - 4)

    neck_hole = cut_dil & is_neck_col
    bg_hole = cut_dil & (~is_neck_col)

    result = img_bgr.copy()

    # 1. Фонът се възстановява СТРОГО от пиксели на фона (без коса, лице или врат!)
    if np.any(bg_hole):
        bg_mask_u8 = (bg_hole.astype(np.uint8)) * 255
        forbidden = (orig_mask > 0.10) | (face_protect > 0.12) | is_neck_col
        work_bg = img_bgr.copy()
        ring = cv2.dilate(bg_mask_u8, np.ones((45, 45), np.uint8)) > 0
        valid_bg = ring & (~forbidden) & (~bg_hole)
        if np.any(valid_bg):
            bg_median = np.median(img_bgr[valid_bg], axis=0).astype(np.uint8)
        else:
            bg_median = np.array([185, 180, 175], dtype=np.uint8)
        work_bg[forbidden & (~bg_hole)] = bg_median
        inpainted_bg = cv2.inpaint(work_bg, bg_mask_u8, inpaintRadius=8, flags=cv2.INPAINT_TELEA)
        inpainted_bg = cv2.GaussianBlur(inpainted_bg, (7, 7), 1.5)
        alpha_bg = cv2.GaussianBlur(bg_hole.astype(np.float32), (7, 7), 0)[:, :, None]
        result = np.clip(
            result.astype(np.float32) * (1.0 - alpha_bg) + inpainted_bg.astype(np.float32) * alpha_bg,
            0,
            255,
        ).astype(np.uint8)

    # 2. Вратът се възстановява СТРОГО от чистата кожа на врата/брадичката (никога от коса!)
    if np.any(neck_hole):
        skin_sample_zone = (
            (np.abs(gx - nose_x) <= neck_half_w * 0.72)
            & (gy >= chin_y + 3)
            & (orig_mask < 0.14)
            & (face_protect < 0.25)
        )
        if np.sum(skin_sample_zone) > 25:
            skin_color = np.median(img_bgr[skin_sample_zone], axis=0).astype(np.float32)
        else:
            chin_zone = (
                (np.abs(gx - nose_x) <= neck_half_w * 0.55)
                & (gy >= chin_y - 16)
                & (gy <= chin_y)
            )
            skin_color = (
                np.median(img_bgr[chin_zone], axis=0).astype(np.float32) * 0.93
                if np.any(chin_zone)
                else np.array([148.0, 175.0, 212.0], dtype=np.float32)
            )

        rel_nx = (gx - nose_x) / max(neck_half_w, 1.0)
        cyl_shade = 1.0 - 0.13 * (rel_nx ** 2) - 0.11 * np.exp(-((gy - (chin_y + 6)) / 14.0) ** 2)
        neck_fill = np.clip(skin_color[None, None, :] * cyl_shade[:, :, None], 0, 255).astype(np.uint8)
        alpha_neck = cv2.GaussianBlur(neck_hole.astype(np.float32), (7, 7), 0)[:, :, None]
        result = np.clip(
            result.astype(np.float32) * (1.0 - alpha_neck) + neck_fill.astype(np.float32) * alpha_neck,
            0,
            255,
        ).astype(np.uint8)

    return result


def synthesize_photorealistic_curls(
    hair_base_bgr: np.ndarray,
    base_mask: np.ndarray,
    face_protect: np.ndarray,
    core_face_mask: np.ndarray,
    nose_x: int,
    forehead_y: int,
    chin_y: int,
    ear_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Лъскави 3D спираловидни къдрици (Glossy 3D Ringlets):
    - Анатомичен обем по скулите и дължината (без прекалено надуване над темето);
    - Меко преливане около челото и слепоочията с фини къдрици (без твърд многоъгълен изрез);
    - Обемни 3D вълнообразни букли с цилиндрично светлосенъчно моделиране, LIC нишки и гланц.
    """
    h, w, _ = hair_base_bgr.shape
    gy, gx = np.indices((h, w), dtype=np.float32)
    face_h = max(chin_y - forehead_y, 60)
    unit = max(0.75, face_h / 200.0)

    # 1. Анатомичен обем: по-плътен отстрани по скулите, естествен отгоре над темето
    dist_out = cv2.distanceTransform((base_mask < 0.45).astype(np.uint8), cv2.DIST_L2, 5)
    above_brow = np.clip((forehead_y + face_h * 0.18 - gy) / max(face_h * 0.35, 1.0), 0.0, 1.0)
    side_factor = 1.0 - 0.65 * above_brow
    base_expand = (face_h * 0.115) * side_factor

    rng = np.random.default_rng(2026)
    n_macro = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), max(2.5, 6.5 * unit))
    n_macro = n_macro / (np.std(n_macro) + 1e-6)
    n_coil = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), max(1.2, 2.2 * unit))
    n_coil = n_coil / (np.std(n_coil) + 1e-6)

    curl_edge_radius = base_expand + (4.8 * unit) * n_macro + (3.8 * unit) * n_coil
    curly_alpha = np.clip((curl_edge_radius - dist_out) / max(2.2, 2.8 * unit), 0.0, 1.0)

    # 2. 3D спираловидни букли (преплетени S-спирали + вихрово поле)
    psi_large = cv2.GaussianBlur(
        rng.standard_normal((h, w)).astype(np.float32), (0, 0), max(3.5, 9.5 * unit)
    ) * (14.0 * unit)
    psi_med = cv2.GaussianBlur(
        rng.standard_normal((h, w)).astype(np.float32), (0, 0), max(1.8, 4.4 * unit)
    ) * (7.5 * unit)
    psi = psi_large + psi_med + gx * 0.42

    dpsi_dy, dpsi_dx = np.gradient(psi)
    vx = -dpsi_dy
    vy = dpsi_dx
    mag = np.hypot(vx, vy) + 1e-5
    vx /= mag
    vy /= mag

    step_px = max(1.1, 1.45 * unit)
    curl_fibers = lic_hair_strands(vx, vy, h, w, steps=8, step_px=step_px, seed=314)

    coil_freq_y = 0.24 / unit
    coil_freq_x = 0.16 / unit
    coil_phase = (
        gy * coil_freq_y
        + np.sin(gx * coil_freq_x + psi_large * (0.12 / unit)) * 2.4
        + psi_med * (0.18 / unit)
    )
    ringlet_3d = np.sin(coil_phase)
    ringlet_crest = np.maximum(0.0, ringlet_3d) ** 1.6
    ringlet_groove = np.minimum(0.0, ringlet_3d)

    # 3. Усукване на естествените кичури по спиралите
    warp_disp_x = vx * (6.2 * unit) + np.cos(coil_phase) * (3.2 * unit)
    warp_disp_y = vy * (6.2 * unit) + np.sin(coil_phase) * (2.4 * unit)
    map_x = np.clip(gx + warp_disp_x, 0, w - 1).astype(np.float32)
    map_y = np.clip(gy + warp_disp_y, 0, h - 1).astype(np.float32)
    warped_hair = cv2.remap(
        hair_base_bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )

    lab = cv2.cvtColor(warped_hair, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_orig = lab[:, :, 0]
    l_macro = cv2.GaussianBlur(l_orig, (0, 0), max(5.0, 14.0 * unit))
    l_base = 0.45 * l_orig + 0.55 * l_macro

    strand_gloss = ringlet_crest * np.clip(0.55 + 0.45 * curl_fibers, 0.1, 1.6) * 26.0
    l_curly = (
        l_base
        + ringlet_groove * 20.0
        + ringlet_crest * 12.0
        + curl_fibers * 8.5
        + strand_gloss
    )
    lab[:, :, 0] = np.clip(l_curly, 8.0, 252.0)
    curly_bgr = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # 4. Меко преливане около лицето (без твърд изрез по многоъгълник!)
    outer_ring = (curly_alpha > 0.04) & (curly_alpha < 0.98)
    strand_cutout = np.clip(0.58 + 0.42 * curl_fibers + 0.25 * ringlet_3d, 0.15, 1.0)
    curly_alpha = np.where(outer_ring, curly_alpha * strand_cutout, curly_alpha)

    wispy_zone = (face_protect > 0.05) & (core_face_mask < 0.5) & (gy < ear_y + face_h * 0.15)
    wispy_allowance = np.clip(0.45 + 0.55 * curl_fibers, 0.0, 0.65)
    effective_face_block = np.where(
        wispy_zone,
        np.maximum(core_face_mask, face_protect * (1.0 - wispy_allowance)),
        face_protect,
    )
    curly_alpha = np.clip(curly_alpha * (1.0 - effective_face_block), 0.0, 1.0)

    return curly_bgr, curly_alpha


def style_and_recolor_hair_cv(
    img_bgr: np.ndarray,
    color_id: str,
    texture: str = "права",
    length: str = "средна",
    intensity: float = 0.78,
) -> tuple[np.ndarray, bool]:
    """Локален OpenCV + MediaPipe двигател за виртуално оформяне и боядисване без артефакти."""
    if color_id not in HAIR_COLORS or hair_segmenter is None:
        return img_bgr.copy(), False

    h, w, _ = img_bgr.shape
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    seg_result = hair_segmenter.segment(mp_image)

    if seg_result.confidence_masks and len(seg_result.confidence_masks) > 1:
        raw_mask = np.squeeze(seg_result.confidence_masks[1].numpy_view()).astype(np.float32)
    elif seg_result.category_mask is not None:
        raw_mask = (np.squeeze(seg_result.category_mask.numpy_view()) == 1).astype(np.float32)
    else:
        return img_bgr.copy(), False

    if raw_mask.shape[:2] != (h, w):
        raw_mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_LINEAR)

    if float(np.max(raw_mask)) < 0.20:
        return img_bgr.copy(), False

    geom = get_face_geometry(img_rgb, h, w)
    face_protect = geom["face_mask"]
    core_face_mask = geom["core_face_mask"]
    nose_x = geom["nose_x"]
    forehead_y = geom["forehead_y"]
    chin_y = geom["chin_y"]
    ear_y = geom["ear_y"]
    face_h = max(chin_y - forehead_y, 60)
    unit = max(0.75, face_h / 200.0)

    orig_mask = np.clip((raw_mask - 0.18) / 0.68, 0.0, 1.0) * (1.0 - face_protect)
    mask = orig_mask.copy()

    ys, xs = np.where(mask > 0.30)
    if len(ys) == 0:
        return img_bgr.copy(), False

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())

    grid_y, grid_x = np.indices((h, w), dtype=np.float32)
    len_mode = (length or "средна").strip().lower()
    tex = (texture or "права").strip().lower()

    # 1. Естествена линия на подстригване (без правоъгълно отсичане с линия!)
    cut_line_map = None
    min_cut_y = float(h + 100)
    neck_shadow = np.zeros((h, w), dtype=np.float32)

    if len_mode in ("къса", "средна"):
        rel_dx = np.abs(grid_x - nose_x) / max(face_h * 0.55, 1.0)
        if len_mode == "къса":
            cut_base = chin_y + (0.12 * face_h if tex == "права" else 0.16 * face_h)
            arch_curve = -14.0 * unit * (rel_dx ** 1.6)
            back_lift = -8.0 * unit * np.exp(-((grid_x - nose_x) / max(face_h * 0.25, 1.0)) ** 2)
        else:
            cut_base = chin_y + 0.85 * face_h
            arch_curve = -10.0 * unit * (rel_dx ** 1.5)
            back_lift = 0.0

        wispy_tips = (
            7.5 * unit * np.sin(grid_x * (0.36 / unit))
            + 4.0 * unit * np.cos(grid_x * (0.92 / unit) + 0.7)
        )
        cut_line = cut_base + arch_curve + back_lift + wispy_tips

        if y_max > cut_base + 14:
            cut_line_map = cut_line
            min_cut_y = float(np.min(cut_line))
            feather_px = max(14.0, 20.0 * unit)
            keep_factor = np.clip((cut_line - grid_y) / feather_px, 0.0, 1.0)
            kept_mask = mask * keep_factor

            if len_mode == "къса":
                below_ear = np.clip((grid_y - ear_y) / max(face_h * 0.55, 1.0), 0.0, 1.0)
                inward_pull = (grid_x - nose_x) * (0.12 * below_ear)
                pull_map_x = np.clip(grid_x + inward_pull, 0, w - 1).astype(np.float32)
                kept_mask = cv2.remap(kept_mask, pull_map_x, grid_y, interpolation=cv2.INTER_LINEAR)

            mask = kept_mask * (1.0 - face_protect)

            shadow_band = np.exp(-((grid_y - (cut_line + 4.0)) ** 2) / (2 * (6.0 ** 2)))
            horiz_span = (np.abs(grid_x - nose_x) < (x_max - x_min) * 0.48).astype(np.float32)
            neck_shadow = 11.0 * shadow_band * horiz_span * (1.0 - mask) * (1.0 - face_protect)

            ys, xs = np.where(mask > 0.30)
            if len(ys) == 0:
                base_canvas = clean_shortened_region(
                    img_bgr, orig_mask, mask, face_protect, nose_x, chin_y, face_h, min_cut_y
                )
                return base_canvas, True
            y_min, y_max = int(ys.min()), int(ys.max())
            x_min, x_max = int(xs.min()), int(xs.max())

    # ROI около косата
    pad = int(face_h * 0.42)
    rx1 = max(0, x_min - pad)
    rx2 = min(w, x_max + pad)
    ry1 = max(0, y_min - pad)
    ry2 = min(h, y_max + pad)

    roi_bgr = img_bgr[ry1:ry2, rx1:rx2]
    roi_mask = mask[ry1:ry2, rx1:rx2]
    roi_face = face_protect[ry1:ry2, rx1:rx2]
    roi_core_face = core_face_mask[ry1:ry2, rx1:rx2]
    rh, rw = roi_bgr.shape[:2]
    r_nose_x = nose_x - rx1
    r_forehead_y = forehead_y - ry1
    r_chin_y = chin_y - ry1
    r_ear_y = ear_y - ry1

    hair_h = max(y_max - y_min, 32)
    hair_w = max(x_max - x_min, 32)

    r_gy, r_gx = np.indices((rh, rw), dtype=np.float32)
    rel_y = np.clip((r_gy - (y_min - ry1)) / float(hair_h), 0.0, 1.0)
    root_fade = np.clip((rel_y - 0.08) / 0.20, 0.0, 1.0)

    # Закотвяне към лицето: 0 при границата на бузите/слепоочията -> 1 навън -> НИКОГА бели процепи до лицето!
    dist_to_face = cv2.distanceTransform((roi_face < 0.25).astype(np.uint8), cv2.DIST_L2, 5)
    face_anchor = np.clip(dist_to_face / max(face_h * 0.16, 1.0), 0.0, 1.0) ** 1.35

    bin_hair = (roi_mask > 0.45).astype(np.uint8)
    hair_sharp = extrapolate_hair_sharp(roi_bgr, bin_hair)

    styled_roi = hair_sharp.copy()
    work_mask_roi = roi_mask.copy()

    if tex == "права":
        # 1. Плавно изправяне на кривата без отлепяне от бузите
        disp_x = np.zeros((rh, rw), dtype=np.float32)
        for x_start, x_end in [(0, max(1, r_nose_x)), (max(0, r_nose_x), rw)]:
            sub_m = (roi_mask[:, x_start:x_end] > 0.35).astype(np.float32)
            row_sums = np.sum(sub_m, axis=1)
            valid = row_sums > max(6, int(6 * unit))
            if np.any(valid):
                x_coords = np.arange(x_start, x_end, dtype=np.float32)[None, :]
                cx = np.sum(sub_m * x_coords, axis=1) / np.maximum(row_sums, 1.0)
                hw = row_sums * 0.5
                all_y = np.arange(rh, dtype=np.float32)
                cx_i = np.interp(all_y, all_y[valid], cx[valid])
                hw_i = np.interp(all_y, all_y[valid], hw[valid])
                k_sm = max(55, (hair_h // 2) | 1)
                cx_s = cv2.GaussianBlur(cx_i[:, None], (1, k_sm), 0)[:, 0]
                hw_s = cv2.GaussianBlur(hw_i[:, None], (1, k_sm), 0)[:, 0]
                scale_w = np.clip(hw_i / np.maximum(hw_s, 6.0 * unit), 0.78, 1.28)
                x_grid_sub = r_gx[:, x_start:x_end]
                src_x = cx_i[:, None] + (x_grid_sub - cx_s[:, None]) * scale_w[:, None]
                disp_x[:, x_start:x_end] = src_x - x_grid_sub

        disp_x = disp_x * root_fade * face_anchor
        map_x = np.clip(r_gx + disp_x, 0, rw - 1).astype(np.float32)

        styled_roi = cv2.remap(
            styled_roi, map_x, r_gy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        work_mask_roi = cv2.remap(
            work_mask_roi, map_x, r_gy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )

        # Затваряне на малки вдлъбнатини ПРЕДИ повторно прилагане на естествената линия на подстригване
        close_h = max(17, (hair_h // 9) | 1)
        work_mask_roi = cv2.morphologyEx(work_mask_roi, cv2.MORPH_CLOSE, np.ones((close_h, 3), np.uint8))
        work_mask_roi = np.clip((work_mask_roi - 0.30) / 0.35, 0.0, 1.0)

        if cut_line_map is not None:
            roi_cut = cut_line_map[ry1:ry2, rx1:rx2]
            feather_px = max(14.0, 20.0 * unit)
            work_mask_roi *= np.clip((roi_cut - r_gy) / feather_px, 0.0, 1.0)

        # 2. Запазваме естествения детайл на косъма (55%) + копринено изглаждане по дължина + блясък
        crown_arch = np.exp(-((r_gy - r_forehead_y) / max(face_h * 0.45, 1.0)) ** 2)
        vx_s = np.sign(r_gx - r_nose_x) * 0.28 * crown_arch * (1.0 - root_fade)
        vy_s = np.sqrt(np.maximum(0.1, 1.0 - vx_s ** 2))

        step_px = max(1.1, 1.45 * unit)
        lic_s = lic_hair_strands(vx_s, vy_s, rh, rw, steps=7, step_px=step_px, seed=42)

        s_lab = cv2.cvtColor(styled_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_s = s_lab[:, :, 0]
        l_along_strand = directional_smooth_1d(l_s, vx_s, vy_s, steps=7, step_px=max(1.5, 1.9 * unit))
        l_blended = 0.55 * l_s + 0.45 * l_along_strand

        strand_phase = 0.22 * lic_s
        sheen = (
            18.0
            * np.exp(-(((rel_y + strand_phase * 0.04) - 0.36) ** 2) / (2 * (0.06 ** 2)))
            * np.clip(0.65 + 0.35 * lic_s, 0.2, 1.3)
        )
        l_straight = np.clip(l_blended + lic_s * 6.5 + sheen, 10.0, 252.0)
        s_lab[:, :, 0] = (1.0 - root_fade) * l_s + root_fade * l_straight
        styled_roi = cv2.cvtColor(s_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

        bottom_zone = np.clip((rel_y - 0.78) / 0.22, 0.0, 1.0)
        tip_taper = np.clip(0.78 + 0.32 * lic_s, 0.30, 1.0)
        work_mask_roi = work_mask_roi * ((1.0 - bottom_zone) + bottom_zone * tip_taper)

    elif tex == "вълниста":
        # Меки, плавни S-вълни, закотвени към лицето (без бели процепи до бузите!)
        amp_x = min(7.5 * unit, max(4.2 * unit, hair_w * 0.032))
        wave_len_y = max(46.0 * unit, hair_h * 0.34)
        lock_offset = 1.05 * np.sin((r_gx - r_nose_x) / max(18.0 * unit, 1.0))
        phase = (
            (2.0 * np.pi * (r_gy - (y_min - ry1)) / wave_len_y)
            + np.abs(r_gx - r_nose_x) * (0.020 / unit)
            + lock_offset
        )
        disp_x = amp_x * np.sin(phase) * root_fade * face_anchor
        disp_y = (amp_x * 0.20) * np.cos(phase) * root_fade * face_anchor

        map_x = np.clip(r_gx + disp_x, 0, rw - 1).astype(np.float32)
        map_y = np.clip(r_gy + disp_y, 0, rh - 1).astype(np.float32)
        styled_roi = cv2.remap(
            styled_roi, map_x, r_gy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        work_mask_roi = cv2.remap(
            work_mask_roi, map_x, r_gy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        work_mask_roi = np.clip((work_mask_roi - 0.28) / 0.34, 0.0, 1.0)

        dx_dy = amp_x * (2.0 * np.pi / wave_len_y) * np.cos(phase) * root_fade
        norm = np.hypot(dx_dy, 1.0)
        vx_w = dx_dy / norm
        vy_w = 1.0 / norm
        lic_w = lic_hair_strands(vx_w, vy_w, rh, rw, steps=7, step_px=max(1.1, 1.45 * unit), seed=77)

        w_lab = cv2.cvtColor(styled_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_w = w_lab[:, :, 0]
        l_along = directional_smooth_1d(l_w, vx_w, vy_w, steps=6, step_px=max(1.3, 1.7 * unit))
        l_base_w = 0.55 * l_w + 0.45 * l_along
        wave_crest = np.maximum(0.0, np.cos(phase)) ** 1.35
        wave_trough = np.minimum(0.0, np.cos(phase))
        lock_groove = -5.0 * (np.cos((r_gx - r_nose_x) / max(18.0 * unit, 1.0)) ** 4)
        wave_shade = (21.0 * wave_crest + 18.0 * wave_trough + lock_groove) * root_fade
        w_lab[:, :, 0] = (1.0 - root_fade) * l_w + root_fade * np.clip(
            l_base_w + lic_w * 7.5 + wave_shade, 10.0, 252.0
        )
        styled_roi = cv2.cvtColor(w_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    elif tex == "къдрава":
        styled_roi, work_mask_roi = synthesize_photorealistic_curls(
            hair_sharp, roi_mask, roi_face, roi_core_face, r_nose_x, r_forehead_y, r_chin_y, r_ear_y
        )

    if tex != "къдрава":
        work_mask_roi = np.clip(work_mask_roi * (1.0 - roi_face), 0.0, 1.0)
    work_mask_roi = cv2.GaussianBlur(work_mask_roi, (3, 3), 0.55)

    styled_hair = img_bgr.copy()
    styled_hair[ry1:ry2, rx1:rx2] = styled_roi
    work_mask = np.zeros((h, w), dtype=np.float32)
    work_mask[ry1:ry2, rx1:rx2] = work_mask_roi
    if tex != "къдрава":
        work_mask = work_mask * (1.0 - face_protect)
    else:
        work_mask = work_mask * (1.0 - core_face_mask)

    # Възстановяване САМО на отрязаната долна зона (под min_cut_y) -> без бели петна до бузите!
    base_canvas = clean_shortened_region(
        img_bgr, orig_mask, work_mask, face_protect, nose_x, chin_y, face_h, min_cut_y
    )

    # 3. CIELAB преоцветяване
    hex_str = HAIR_COLORS[color_id]["hex"].lstrip("#")
    r_c, g_c, b_c = int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16)
    target_bgr = np.uint8([[[b_c, g_c, r_c]]])
    target_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    l_target, a_target, b_target = target_lab

    img_lab = cv2.cvtColor(styled_hair, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_orig = img_lab[:, :, 0]
    a_orig = img_lab[:, :, 1]
    b_orig = img_lab[:, :, 2]

    gamma = 128.0 / float(np.clip(l_target, 72.0, 215.0))
    gamma = 1.0 + (gamma - 1.0) * intensity * 0.72
    l_norm = np.clip(l_orig / 255.0, 0.0, 1.0)
    l_new = np.clip((l_norm ** gamma) * 255.0, 6.0, 255.0)

    a_new = (1.0 - intensity) * a_orig + intensity * a_target
    b_new = (1.0 - intensity) * b_orig + intensity * b_target

    dyed_lab = np.stack([l_new, a_new, b_new], axis=-1).astype(np.uint8)
    dyed_bgr = cv2.cvtColor(dyed_lab, cv2.COLOR_LAB2BGR)

    # 4. Насочен Unsharp Mask само върху косата
    hair_blur = cv2.GaussianBlur(dyed_bgr, (0, 0), 1.0)
    sharp_amount = 1.48 if tex == "къдрава" else 1.40
    dyed_crisp = cv2.addWeighted(dyed_bgr, sharp_amount, hair_blur, -(sharp_amount - 1.0), 0).astype(np.float32)

    canvas_f = base_canvas.astype(np.float32)
    if np.any(neck_shadow > 0):
        canvas_f = np.clip(canvas_f - neck_shadow[:, :, None], 0, 255)

    alpha = work_mask[:, :, None]
    blended = (1.0 - alpha) * canvas_f + alpha * dyed_crisp
    return np.clip(blended, 0, 255).astype(np.uint8), True


def style_and_recolor_hair(
    img_bgr: np.ndarray,
    color_id: str,
    texture: str = "права",
    length: str = "средна",
    intensity: float = 0.78,
) -> tuple[np.ndarray, bool]:
    """Използва генеративен Flux Kontext (ако има FAL_KEY) или локалния OpenCV/MediaPipe двигател."""
    ai_img = try_generative_ai_hairstyle(img_bgr, color_id, texture, length)
    if ai_img is not None:
        return ai_img, True
    return style_and_recolor_hair_cv(img_bgr, color_id, texture=texture, length=length, intensity=intensity)


def analyze_skin_undertone(img_bgr: np.ndarray, cheek_pt: tuple) -> dict:
    """Колориметричен анализ на подтона на кожата в CIELAB пространство."""
    h, w, _ = img_bgr.shape
    cx, cy = cheek_pt
    r = max(10, int(min(h, w) * 0.03))
    x1, x2 = max(0, cx - r), min(w, cx + r)
    y1, y2 = max(0, cy - r), min(h, cy + r)
    roi = img_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return {
            "undertone": "неутрален",
            "undertone_key": "неутрален",
            "color_tip": "Подхождат ти балансирани натурални нюанси.",
        }

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    mean_a = float(np.mean(lab[:, :, 1])) - 128.0
    mean_b = float(np.mean(lab[:, :, 2])) - 128.0

    if mean_b > 16.5:
        return {
            "undertone": "топъл (златист / прасковен)",
            "undertone_key": "топъл",
            "color_tip": "Топли нюанси като медено русо, карамел, топъл шоколад и медно рижаво озаряват тена ти.",
        }
    elif mean_b < 11.5 and mean_a > 6.0:
        return {
            "undertone": "студен (розов / пепеляв)",
            "undertone_key": "студен",
            "color_tip": "Студени нюанси като пепеляво русо, студено еспресо, платинено и вишнево бургунди подчертават кожата ти.",
        }
    else:
        return {
            "undertone": "неутрален",
            "undertone_key": "неутрален",
            "color_tip": "Имаш универсален неутрален подтон — стоят ти еднакво добре както меки топли отблясъци, така и наситени натурални тонове.",
        }


def retrieve_hairstyles(face_shape: str, length: str, texture: str, top_k: int = 3) -> list:
    """RAG извличане чрез косинусово сходство и филтриране по форма, дължина и текстура."""
    candidates = [
        i
        for i, h in enumerate(HAIRSTYLES_DB)
        if h["length"] == length and texture in h["textures"]
    ]
    if not candidates:
        candidates = [i for i, h in enumerate(HAIRSTYLES_DB) if h["length"] == length]
    if not candidates:
        candidates = list(range(len(HAIRSTYLES_DB)))

    query = f"{face_shape} лице {length} {texture} коса"
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, DB_MATRIX)[0]

    scored = []
    for idx in candidates:
        score = float(sims[idx])
        if face_shape in HAIRSTYLES_DB[idx]["face_shapes"]:
            score += 0.35
        scored.append((score, HAIRSTYLES_DB[idx]))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:top_k]]


def generate_stylist_advice(
    face_shape: str,
    probabilities: dict,
    undertone_info: dict,
    length: str,
    texture: str,
    matches: list,
    user_note: str,
) -> str:
    """Генериране на персонален съвет чрез локален Ollama модел или RAG шаблонен синтезатор."""
    context_str = "\n".join(
        [f"- {m['name']}: {m['why']} (Съвет за салона: {m['salon_tip']})" for m in matches]
    )
    prompt = (
        f"Ти си AuraStyle AI — професионален стилист. Отговори на български език в 3 кратки абзаца.\n"
        f"Форма на лицето: {face_shape} (разпределение: {probabilities}).\n"
        f"Подтон на кожата: {undertone_info['undertone']}.\n"
        f"Избрана дължина: {length}, структура на косата: {texture}.\n"
        f"Бележка от потребителя: {user_note or 'няма'}.\n"
        f"Подбрани прически от RAG базата:\n{context_str}\n\n"
        f"Обясни защо тези прически балансират чертите на {face_shape} лице и добави кратък съвет за цвят."
    )

    try:
        res = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "qwen2.5:7b", "prompt": prompt, "stream": False},
            timeout=5,
        )
        if res.status_code == 200:
            text = res.json().get("response", "").strip()
            if text:
                return text
    except Exception:
        pass

    top_prob = probabilities[face_shape]
    summary = (
        f"Морфометричният анализ на 478 ключови точки определи, че лицето ти е с **{face_shape}** форма "
        f"(увереност на модела: **{top_prob}%**), а колориметричният анализ отчете **{undertone_info['undertone']}** подтон.\n\n"
        f"За **{length}** и **{texture}** коса основната ни цел е да подчертаем естествените ти скули и да създадем хармоничен баланс на пропорциите. "
        f"Най-силният избор за теб е **{matches[0]['name']}** — {matches[0]['why'].lower()}\n\n"
        f"**Съвет за цвета:** {undertone_info['color_tip']}"
    )
    if user_note:
        summary += f"\n\n**Спрямо твоето желание („{user_note}“):** Обърни внимание на препоръките за поддръжка в картите по-долу и покажи описанието на своя фризьор."
    return summary


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def serve_home():
    return FileResponse(os.path.join("static", "index.html"))


@app.get("/api/metrics")
async def get_metrics():
    return {
        **MODEL_METRICS,
        "rag_mode": "TF-IDF Vector Space + Cosine Similarity",
        "hair_segmentation": "MediaPipe Hair Segmenter + Anatomical 3D Ringlet & LIC Flow",
        "privacy_mode": "RAM-only (Zero Disk Storage)",
    }


@app.post("/api/analyze")
async def analyze_face(
    image: UploadFile = File(...),
    length: str = Form("средна"),
    texture: str = Form("права"),
    hair_color: str = Form(""),
    note: Optional[str] = Form(""),
):
    contents = await image.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Невалиден файл. Моля, качи снимка във формат JPG или PNG.")

    remember_length(contents, length)

    h, w, _ = img_bgr.shape
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    detection = face_detector.detect(mp_image)
    if not detection.face_landmarks:
        raise HTTPException(
            status_code=422,
            detail="Не успяхме да открием лице на снимката. Използвай по-ясна снимка анфас на добра светлина.",
        )

    lm = detection.face_landmarks[0]
    pt = lambda idx: (int(lm[idx].x * w), int(lm[idx].y * h))

    nose_tip = pt(1)
    cheek_l, cheek_r = pt(234), pt(454)
    dist_l = euclidean_dist(nose_tip, cheek_l)
    dist_r = euclidean_dist(nose_tip, cheek_r)
    symmetry_ratio = min(dist_l, dist_r) / max(dist_l, dist_r, 1.0)
    if symmetry_ratio < 0.45:
        raise HTTPException(
            status_code=422,
            detail="Лицето е завъртяно твърде много в профил. Качи снимка, на която гледаш право към камерата, за да измерим точно пропорциите.",
        )

    forehead_top = pt(10)
    chin_bottom = pt(152)
    forehead_l, forehead_r = pt(103), pt(332)
    jaw_l, jaw_r = pt(172), pt(397)
    chin_l, chin_r = pt(149), pt(378)

    face_len = euclidean_dist(forehead_top, chin_bottom)
    cheek_w = max(euclidean_dist(cheek_l, cheek_r), 1.0)
    forehead_w = max(euclidean_dist(forehead_l, forehead_r), 1.0)
    jaw_w = euclidean_dist(jaw_l, jaw_r)
    chin_w = euclidean_dist(chin_l, chin_r)

    features = np.array([[
        face_len / cheek_w,
        forehead_w / cheek_w,
        jaw_w / cheek_w,
        jaw_w / forehead_w,
        chin_w / cheek_w,
    ]])

    probs_raw = shape_classifier.predict_proba(features)[0]
    classes = shape_classifier.classes_
    probabilities = {
        cls: round(float(p) * 100, 1)
        for cls, p in sorted(zip(classes, probs_raw), key=lambda x: x[1], reverse=True)
    }
    best_shape = next(iter(probabilities))

    cheek_sample = (int((nose_tip[0] + cheek_l[0]) / 2), int((nose_tip[1] + cheek_l[1]) / 2))
    undertone_info = analyze_skin_undertone(img_bgr, cheek_sample)

    annotated = img_bgr.copy()
    cv2.line(annotated, forehead_top, chin_bottom, (218, 165, 32), 2)
    cv2.line(annotated, cheek_l, cheek_r, (186, 85, 211), 2)
    cv2.line(annotated, forehead_l, forehead_r, (64, 224, 208), 2)
    cv2.line(annotated, jaw_l, jaw_r, (102, 205, 170), 2)
    for point in [forehead_top, chin_bottom, cheek_l, cheek_r, forehead_l, forehead_r, jaw_l, jaw_r]:
        cv2.circle(annotated, point, 5, (255, 255, 255), -1)
        cv2.circle(annotated, point, 6, (40, 40, 40), 1)

    annotated_b64 = encode_image_b64(annotated)
    original_b64 = encode_image_b64(img_bgr)

    u_key = undertone_info.get("undertone_key", "неутрален")
    default_color_map = {"топъл": "caramel", "студен": "cool_espresso", "неутрален": "chestnut"}
    active_color_id = hair_color if hair_color in HAIR_COLORS else default_color_map.get(u_key, "chestnut")

    dyed_bgr, hair_detected = style_and_recolor_hair(
        img_bgr, active_color_id, texture=texture, length=length, intensity=0.78
    )
    dyed_b64 = encode_image_b64(dyed_bgr)

    matches = retrieve_hairstyles(best_shape, length, texture)
    advice = generate_stylist_advice(
        best_shape, probabilities, undertone_info, length, texture, matches, note or ""
    )

    return {
        "face_shape": best_shape,
        "probabilities": probabilities,
        "undertone": undertone_info,
        "measurements": {
            "length_to_width": round(face_len / cheek_w, 2),
            "forehead_to_cheek": round(forehead_w / cheek_w, 2),
            "jaw_to_cheek": round(jaw_w / cheek_w, 2),
        },
        "original_image": original_b64,
        "annotated_image": annotated_b64,
        "dyed_image": dyed_b64,
        "active_color_id": active_color_id,
        "active_texture": texture,
        "active_length": length,
        "hair_detected": hair_detected,
        "hair_colors": HAIR_COLORS,
        "recommendations": matches,
        "advice": advice,
    }


@app.post("/api/recolor")
async def recolor_only(
    image: UploadFile = File(...),
    color_id: str = Form("caramel"),
    texture: str = Form("права"),
    length: str = Form(""),
    intensity: float = Form(0.78),
):
    """Бърза смяна на цвета, дължината (къса/средна/дълга) и текстурата в реално време."""
    contents = await image.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Невалидна снимка.")

    active_length = length.strip() if length and length.strip() else recall_length(contents, "средна")
    if length and length.strip():
        remember_length(contents, active_length)

    intensity = float(np.clip(intensity, 0.25, 1.0))
    dyed_bgr, hair_detected = style_and_recolor_hair(
        img_bgr, color_id, texture=texture, length=active_length, intensity=intensity
    )

    return {
        "original_image": encode_image_b64(img_bgr),
        "dyed_image": encode_image_b64(dyed_bgr),
        "color_id": color_id,
        "texture": texture,
        "length": active_length,
        "color_info": HAIR_COLORS.get(color_id, {}),
        "hair_detected": hair_detected,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)