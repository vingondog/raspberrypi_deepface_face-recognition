import os
import shutil
import cv2
import pymysql
import numpy as np
import json
import traceback
import threading
import time
import re
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, Request, Form
from typing import List, Optional
import uvicorn
from deepface import DeepFace
from ultralytics import YOLO
from scipy.spatial import distance as dist
import requests
from PIL import ImageFont, ImageDraw, Image



app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RECEIVED_DIR = os.path.join(BASE_DIR, "all_received")
DEBUG_DIR = os.path.join(BASE_DIR, "debug_frames")
os.makedirs(RECEIVED_DIR, exist_ok=True)
os.makedirs(DEBUG_DIR, exist_ok=True)
print(f" 프레임 저장 폴더: {DEBUG_DIR}")


discordwebhook = os.environ.get("DISCORD_WEBHOOK","",)


DB_CONFIG = dict(
    host=os.environ.get("DB_HOST", "localhost"),
    user=os.environ.get("DB_USER", ""),
    password=os.environ.get("DB_PASSWORD", ""),
    db=os.environ.get("DB_NAME", "capstonedb"),
    charset="utf8mb4",
    cursorclass=pymysql.cursors.DictCursor,
)

# ---- 실시간 표시용 상태 ---------------------------------------------------------
raw_frame = None
raw_frame_time = 0.0            
raw_frame_lock = threading.Lock()

latest_person_results = []
latest_result_time = 0.0
latest_event_time = 0.0
results_lock = threading.Lock()
RESULT_TTL_SEC = 5.0

WINDOW_NAME = "Surveillance View"

FONT_CANDIDATES = [
    "C:/Windows/Fonts/malgun.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
]
FONT_PATH = next((p for p in FONT_CANDIDATES if os.path.exists(p)), None)
if FONT_PATH is None:
    print("한글 폰트를 찾지 못했습니다. 라벨이 깨질 수 있습니다. "
          "(Linux라면 'sudo apt install fonts-nanum' 후 서버를 재시작하세요)")
LABEL_FONT = ImageFont.truetype(FONT_PATH, 28) if FONT_PATH else None


def draw_label_korean(frame, text, position, color_bgr):
    if LABEL_FONT is None:
        cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_bgr, 2)
        return frame
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
    draw.text(position, text, font=LABEL_FONT, fill=color_rgb)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def send_discord_alert(image_path, title="침입자 감지"):
    if not discordwebhook:
        print(" [알림 생략] DISCORD_WEBHOOK이 설정되지 않았습니다.")
        return
    caption = f" **{title}** | **일시:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    payload = {"content": caption}
    try:
        with open(image_path, 'rb') as fh:
            image_bytes = fh.read()
        files = {
            'payload_json': (None, json.dumps(payload)),
            'file': (os.path.basename(image_path), image_bytes)
        }
        response = requests.post(discordwebhook, files=files, timeout=10)
        if response.status_code in [200, 204]:
            print("디스코드 채널로 전송 완료했습니다.")
        else:
            print(f"알림 전송 실패: {response.text}")
    except Exception as e:
        print(f"통신 에러 발생: {e}")


# ---- 모델 예열 -----------------------------------------------------------------
print("ArcFace 모델 예열 중... 잠시만 기다려주세요.")
yolo_model = YOLO("yolov8n.pt")
dummy = np.zeros((224, 224, 3), dtype=np.uint8)
JUNK_EMBEDDING = DeepFace.represent(dummy, model_name="ArcFace", enforce_detection=False)[0]["embedding"]
DeepFace.represent(dummy, model_name="ArcFace", enforce_detection=False, detector_backend="mtcnn")
yolo_model(dummy, verbose=False)

# ---- 안티스푸핑 설정 ------------------------------------------------------------
ANTI_SPOOF_ENABLED = True
SPOOF_MIN_SCORE = 0.52          # 모델이 '위조'라고 답했을 때, 이 확신도 이상이어야 위조 프레임으로 셈
                    
SPOOF_STRONG_SCORE = 0.70       
ANTISPOOF_FAIL_CLOSED = True   

SPOOF_ALERT_COUNT = 1           # 위조 의심이 이 횟수만큼 연속되면 알림 (한 프레임 오판으로 인가자에게 알림이 가는 것 방지)
SPOOF_WINDOW_SEC = 12.0         # 이 시간(초) 안에 이어져야 '연속'으로 인정
SPOOF_ALERT_COOLDOWN_SEC = 30.0 # 위조 알림을 한 번 보낸 뒤 이 시간 동안은 같은 사유로 다시 알리지 않음

LIVENESS_MIN_SCORE = 0.90
LIVENESS_SUSPECT_BELOW = 0.70
LIVENESS_SINGLE_PASS = 0.97     
LIVENESS_MIN_VALID_FRAMES = 2
LIVENESS_MIN_AGREE = 2
LIVENESS_STRICT_SCORE = 0.95
LIVENESS_SIDE_MIN_SCORE = 0.95   
LIVENESS_SIDE_SPOOF_BELOW = 0.80  
LIVENESS_SIDE_SPOOF_COUNT = 1    
LIVENESS_SPOOF_MEMORY_SEC = 30.0
LIVENESS_TRUST_MIN = 0.85
LIVENESS_TRUST_SEC = 4.0
LIVENESS_SPOOF_COUNT = 2      
LIVENESS_WINDOW_SEC = 12.0
LIVENESS_MULTI_FACE_RELAX = True
LIVENESS_MIN_SCORE_MULTI = 0.55
_liveness_state = {}
_liveness_lock = threading.Lock()


def _new_liveness_state():
    return {"low": 0, "last": 0.0, "trust_until": 0.0, "last_spoof": 0.0}


if ANTI_SPOOF_ENABLED:
    try:
        _t0 = time.perf_counter()
        DeepFace.extract_faces(dummy, detector_backend="mtcnn", enforce_detection=False, align=True, anti_spoofing=True)
        print(f" 안티스푸핑 모델 준비 완료 ({time.perf_counter() - _t0:.1f}s)")
    except Exception as _e:
        print(f" ⚠️ 안티스푸핑 모델을 불러오지 못해 비활성화합니다: {_e}")
        ANTI_SPOOF_ENABLED = False

# ---- 화면형 물체 속 얼굴 감지 ----------------------------------------------------
#휴대폰/노트북/TV를 모두 '화면형 물체'로 취급.
PHONE_SCREEN_CHECK = True
PHONE_FACE_INSIDE_RATIO = 0.8
PHONE_MIN_CONF = 0.30
PHONE_CLASS_NAMES = ("cell phone", "laptop", "tv")
PERSON_MIN_CONF = 0.5
YOLO_DEBUG_CONF = 0.15
PHONE_CLASS_IDS = {cid for cid, nm in yolo_model.names.items() if nm in PHONE_CLASS_NAMES}
if PHONE_SCREEN_CHECK and not PHONE_CLASS_IDS:
    print(" YOLO 모델에 휴대폰/노트북/TV 클래스가 없어 화면형 물체 감지를 비활성화합니다.")
    PHONE_SCREEN_CHECK = False
yolo_lock = threading.Lock()


MULTI_FRAME_MAX = 3             # /upload에서 분석할 최대 프레임 수
RECHECK_FRAMES = 3              # 재확인 때 스트리밍에서 모을 프레임 수
RECHECK_FRAME_GAP = 0.25        # 재확인 프레임 간격(초)


def run_yolo(img):
    with yolo_lock:
        return yolo_model(img, verbose=False, conf=min(PHONE_MIN_CONF, PERSON_MIN_CONF, YOLO_DEBUG_CONF))


def other_objects_from(results, limit=6):
    found = []
    for r in results:
        for b in r.boxes:
            cid = int(b.cls[0])
            if cid == 0:
                continue
            found.append((float(b.conf[0]), yolo_model.names.get(cid, str(cid))))
    found.sort(reverse=True)
    return [f"{name} {conf:.2f}" for conf, name in found[:limit]]


def phone_boxes_from(results):
    out = []
    for r in results:
        for b in r.boxes:
            cid = int(b.cls[0])
            if cid in PHONE_CLASS_IDS and float(b.conf[0]) >= PHONE_MIN_CONF:
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                out.append((x1, y1, x2, y2, yolo_model.names.get(cid, str(cid)), float(b.conf[0])))
    return out


def phone_overlap(box, phone_boxes):
    phone_boxes = phone_boxes or []
    if box is None:
        return 0.0, "", len(phone_boxes)
    fx1, fy1, fx2, fy2 = box
    area = max(1, (fx2 - fx1) * (fy2 - fy1))
    best, best_label = 0.0, ""
    for b in phone_boxes:
        ix = max(0, min(fx2, b[2]) - max(fx1, b[0]))
        iy = max(0, min(fy2, b[3]) - max(fy1, b[1]))
        ratio = (ix * iy) / area
        if ratio > best:
            best, best_label = ratio, b[4]
    return best, best_label, len(phone_boxes)


print(" 모델 준비 완료!")

# ---- DB ------------------------------------------------------------------------
def get_db_connection():
    return pymysql.connect(**DB_CONFIG)


def get_authorized_user_embeddings():
    connection = get_db_connection()
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT user_id, name, embedding, pose, profile_image FROM user")
            return cursor.fetchall()
    finally:
        connection.close()


def save_detection_log(user_id, result, image_path):
    connection = get_db_connection()
    try:
        with connection.cursor() as cursor:
            sql = """
                INSERT INTO detection_log (user_id, result, image_path)
                VALUES (%s, %s, %s)
            """
            cursor.execute(sql, (user_id, result, image_path))
        connection.commit()
        print("탐지 로그가 성공적으로 저장되었습니다.")
    except Exception as e:
        print(f"❌ [DB] 로그 저장 오류: {e}")
    finally:
        connection.close()


# ---- 화면 표시용 결과 ------------------------------------------------------------
def update_latest_results(person_results, event=True):
    global latest_person_results, latest_result_time, latest_event_time
    with results_lock:
        latest_person_results = person_results
        latest_result_time = time.time()
        if event:
            latest_event_time = latest_result_time


def stop_recheck():
    global latest_event_time
    with results_lock:
        latest_event_time = 0.0


def draw_boxes_on_frame(frame, person_results):
    for p in person_results:
        box = p.get("box")
        if box is None:
            continue
        x1, y1, x2, y2 = box
        status = p.get("status") or ("authorized" if p["is_authorized"] else "unauthorized")
        if status == "authorized":
            color = (0, 255, 0)
        elif status == "uncertain":
            color = (0, 165, 255)
        elif status == "spoof":
            color = (255, 0, 255)
        else:
            color = (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if status == "authorized":
            frame = draw_label_korean(frame, p["identity"], (x1, max(0, y1 - 35)), color)
        elif status == "uncertain":
            frame = draw_label_korean(frame, "판정 보류", (x1, max(0, y1 - 35)), color)
        elif status == "spoof":
            frame = draw_label_korean(frame, "위조 의심", (x1, max(0, y1 - 35)), color)
    return frame


@app.post("/stream_frame")
async def receive_stream_frame(request: Request):
    global raw_frame, raw_frame_time
    body = await request.body()
    nparr = np.frombuffer(body, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is not None:
        with raw_frame_lock:
            raw_frame = frame
            raw_frame_time = time.time()
    return {"ok": frame is not None}


# ---- 얼굴 매칭 기준 --------------------------------------------------------------
# 정면 갤러리에서 먼저 판정하고, 정면에서 결론이 안 났을 때만 측면 갤러리를 더 엄격한 기준으로 확인합니다.
FRONT_FAST_ACCEPT_DIST = 0.10   # 이 값 미만이면 즉시 인가
FRONT_ACCEPT_DIST = 0.55        # 정면 인가 기준 (0.45 -> 0.55 완화)
FRONT_AMBIGUOUS_GAP = 0.15      # 1등/2등 사람 사이 거리 차가 이보다 작으면 애매함으로 보류 
SIDE_ACCEPT_DIST = 0.46        
SIDE_MIN_GAP = 0.15             # 측면은 1등/2등 '사람' 사이 거리 차가 이 이상이어야 인가 

# 디버그용: 판정에 쓴 프레임을 인가자여도 지우지 않고 debug_frames 폴더에 남김
DEBUG_KEEP_FRAMES = False
JUNK_REJECT_DIST = 0.30         # 쓰레기 점에서 이 거리 미만이면 '얼굴 특징이 안 뽑힌 임베딩'으로 보고 판정에 쓰지 않음

UNCERTAIN_QUALITY = 0.60        # 실측: 정상 정면 0.88~0.95 / 살짝 돌아감·흐림 0.40~0.50 / 특징 추출 실패 0.07 이하
UNAUTH_MIN_DIST = 0.60          # 등록자와의 최소 거리가 이 값 미만이면 즉시 '비인가자'로 단정하지 않음 
UNCERTAIN_ALERT_COUNT = 3       # 판정 보류가 이 횟수만큼 연속되면 알림
UNCERTAIN_WINDOW_SEC = 12.0     # 이 시간(초) 안에 이어져야 '연속'으로 인정

SHARP_QUALITY = 0.85            # 이 품질 이상이면 선명한 얼굴
UNAUTH_MIN_DIST_SHARP = 0.40    # 선명한 얼굴의 비인가자 판단 거리.흐린 얼굴은 0.60 유지
SHARP_UNCERTAIN_WEIGHT = 2      # 선명한 보류는 1회를 이 값으로 셈 -> 2회 반복이면 알림
SHARP_HOLD_ESCALATE_SEC = 4.0   # 재확인 중 선명한 보류가 이 시간(초) 이상 이어지면 알림
SHARP_HOLD_STALE_SEC = 8.0      # 재확인이 이 시간 이상 끊기면 지속 시간을 처음부터 다시 셈

_sharp_hold_state = {"since": 0.0, "last_seen": 0.0, "last_alert": 0.0}
_uncertain_state = {"count": 0, "last": 0.0}
_uncertain_lock = threading.Lock()
_spoof_state = {"count": 0, "last": 0.0, "last_alert": 0.0}


def classify_result(p):
    if p.get("spoof_suspected"):
        return "spoof"
    if p["is_authorized"]:
        return "authorized"
    if p.get("liveness_pending"):
        return "uncertain"
    if p.get("force_unauth"):
        return "unauthorized"
    if str(p.get("identity", "")).startswith("Unknown (Ambiguous)"):
     
        if p.get("quality", 0.0) >= SHARP_QUALITY and p.get("box") is not None:
            return "unauthorized"
        return "uncertain"
    if p.get("box") is None or p.get("quality", 0.0) < UNCERTAIN_QUALITY:
        return "uncertain"
    min_d = UNAUTH_MIN_DIST_SHARP if p.get("quality", 0.0) >= SHARP_QUALITY else UNAUTH_MIN_DIST
    if p.get("distance", 1.0) < min_d:
        return "uncertain"
    return "unauthorized"


def is_sharp_uncertain(p):
   
    return (p.get("status") == "uncertain"
            and not p.get("liveness_pending")
            and not str(p.get("identity", "")).startswith("Unknown (No Features)")
            and p.get("quality", 0.0) >= SHARP_QUALITY)


def alert_title(statuses):
    if "spoof" in statuses and "unauthorized" not in statuses:
        return "위조 의심 (사진/화면 사용 가능성)"
    return "침입자 감지"


def should_send_alert(statuses, sharp_hold=False):
 
    now_t = time.time()
    with _uncertain_lock:
        if "unauthorized" in statuses:
            _uncertain_state["count"] = 0
            _spoof_state["count"] = 0
            return True, "얼굴이 선명한 미등록자 감지"
        if "spoof" in statuses:
            _uncertain_state["count"] = 0
            if now_t - _spoof_state["last"] > SPOOF_WINDOW_SEC:
                _spoof_state["count"] = 0
            _spoof_state["count"] += 1
            _spoof_state["last"] = now_t
            if now_t - _spoof_state["last_alert"] < SPOOF_ALERT_COOLDOWN_SEC:
                return False, "위조 의심 (직전 알림 후 쿨다운 중)"
            if _spoof_state["count"] >= SPOOF_ALERT_COUNT:
                _spoof_state["count"] = 0
                _spoof_state["last_alert"] = now_t
                return True, f"위조 의심이 {SPOOF_ALERT_COUNT}회 연속"
            return False, f"위조 의심 {_spoof_state['count']}/{SPOOF_ALERT_COUNT}"
        _spoof_state["count"] = 0
        if "uncertain" in statuses:
            if now_t - _uncertain_state["last"] > UNCERTAIN_WINDOW_SEC:
                _uncertain_state["count"] = 0
            _uncertain_state["count"] += SHARP_UNCERTAIN_WEIGHT if sharp_hold else 1
            _uncertain_state["last"] = now_t
            if _uncertain_state["count"] >= UNCERTAIN_ALERT_COUNT:
                _uncertain_state["count"] = 0
                return True, ("선명한 얼굴의 판정 보류가 반복" if sharp_hold else f"판정 불확실이 {UNCERTAIN_ALERT_COUNT}회 연속")
            return False, f"판정 보류 {_uncertain_state['count']}/{UNCERTAIN_ALERT_COUNT}"
        _uncertain_state["count"] = 0
        return False, "전원 인가자"


def sharp_hold_escalated(person_results):
   
    now_t = time.time()
    with _uncertain_lock:
        st = _sharp_hold_state
        if not any(is_sharp_uncertain(p) for p in person_results):
            st["since"] = 0.0
            return False
        if st["since"] == 0.0 or now_t - st["last_seen"] > SHARP_HOLD_STALE_SEC:
            st["since"] = now_t
        st["last_seen"] = now_t
        if now_t - st["since"] >= SHARP_HOLD_ESCALATE_SEC and now_t - st["last_alert"] >= SPOOF_ALERT_COOLDOWN_SEC:
            st["last_alert"] = now_t
            st["since"] = 0.0
            return True
        return False


def filter_junk_rows(rows):
    valid, skipped = [], []
    for r in rows:
        if dist.cosine(json.loads(r['embedding']), JUNK_EMBEDDING) < JUNK_REJECT_DIST:
            skipped.append(str(r.get('profile_image') or '?').replace('\\', '/').split('/')[-1])
        else:
            valid.append(r)
    return valid, skipped


def rank_persons(embedding, rows):
    best = {}
    for r in rows:
        d = dist.cosine(embedding, json.loads(r['embedding']))
        name = r['name']
        if name not in best or d < best[name]['dist']:
            fname = str(r.get('profile_image') or '').replace('\\', '/').split('/')[-1]
            best[name] = {"name": name, "dist": d, "user_id": r['user_id'], "file": fname}
    return sorted(best.values(), key=lambda x: x['dist'])


def match_embedding_to_db(current_embedding, authorized_users):
   
    junk_d = dist.cosine(current_embedding, JUNK_EMBEDDING)
    if junk_d < JUNK_REJECT_DIST:
        return ("Unknown (No Features)", 1.0, None, False, None,
                f"얼굴 특징 추출 불량(쓰레기점 거리 {junk_d:.3f}) -> 판정 불가", junk_d, None)

    front_rows = [u for u in authorized_users if u.get('pose') != 'side']
    side_rows = [u for u in authorized_users if u.get('pose') == 'side']
    front_rank = rank_persons(current_embedding, front_rows)
    side_rank = rank_persons(current_embedding, side_rows)

    identity = "Unknown"
    min_dist = 1.0
    match_user_id = None
    is_authorized = False
    pose_used = None
    name = None

    if front_rank:
        best = front_rank[0]
        min_dist = best['dist']
        gap = abs(front_rank[1]['dist'] - best['dist']) if len(front_rank) >= 2 else None
        if best['dist'] < FRONT_FAST_ACCEPT_DIST:
            identity, match_user_id, is_authorized, pose_used, name = best['name'], best['user_id'], True, "front", best['name']
        elif best['dist'] < FRONT_ACCEPT_DIST:
            if gap is not None and gap < FRONT_AMBIGUOUS_GAP:
                identity = "Unknown (Ambiguous)"
            else:
                identity, match_user_id, is_authorized, pose_used, name = best['name'], best['user_id'], True, "front", best['name']

    if not is_authorized and identity in ("Unknown", "Unknown (Ambiguous)") and side_rank:
        best = side_rank[0]
        gap = (side_rank[1]['dist'] - best['dist']) if len(side_rank) >= 2 else 1.0
        if best['dist'] < min_dist or not front_rank:
            min_dist = best['dist']
        if best['dist'] < SIDE_ACCEPT_DIST and gap >= SIDE_MIN_GAP:
            identity = f"{best['name']}(측면)"
            match_user_id = best['user_id']
            is_authorized = True
            pose_used = "side"
            name = best['name']

    def _fmt(rank):
        return " / ".join(f"{r['name']} {r['dist']:.3f}({r['file']})" for r in rank[:2]) or "-"
    debug_info = f"정면[{_fmt(front_rank)}] 측면[{_fmt(side_rank)}] 쓰레기점거리 {junk_d:.3f}"

    return identity, round(float(min_dist), 4), match_user_id, is_authorized, pose_used, debug_info, junk_d, name

# ---- 안티스푸핑 실행 -------------------------------------------------------------
def _box_iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def run_antispoof(frame):

    t = time.perf_counter()
    try:
        raw = DeepFace.extract_faces(
            img_path=frame, detector_backend="mtcnn",
            enforce_detection=True, align=True, anti_spoofing=True,
        )
    except ValueError as e:
        ms = (time.perf_counter() - t) * 1000
        if "poof" in str(e):
            return None, ms, "spoof_exception"
        return None, ms, f"error:{str(e)[:60]}"
    except Exception as e:
        return None, (time.perf_counter() - t) * 1000, f"error:{str(e)[:60]}"
    ms = (time.perf_counter() - t) * 1000
    faces = []
    for f in raw:
        if "is_real" not in f:
            return None, ms, "error:결과에 is_real 없음(DeepFace 버전 확인)"
        a = f.get("facial_area", {})
        x, y, w, h = a.get("x", 0), a.get("y", 0), a.get("w", 0), a.get("h", 0)
        faces.append({"box": (x, y, x + w, y + h), "is_real": bool(f["is_real"]),
                      "score": float(f.get("antispoof_score", float("nan")))})
    return faces, ms, "ok"


def antispoof_for_box(box, spoof_result):

    if spoof_result is None:
        return None, None, "검사 안 함"
    faces, _ms, note = spoof_result
    if note == "spoof_exception":
        return False, None, None
    if faces is None:
        return None, None, note
    best, best_iou = None, 0.0
    for f in faces:
        v = _box_iou(box, f["box"])
        if v > best_iou:
            best, best_iou = f, v
    if best is None or best_iou < 0.3:
        return None, None, "얼굴 매칭 실패"
    score = best["score"]
    if score != score:   # NaN
        return best["is_real"], None, None
    return best["is_real"], score, None


def to_real_prob(model_real, score):
    if model_real is None or score is None:
        return None
    return score if model_real else 1.0 - score


def mark_spoof(p, reason, record_history=True):
   
    if not p.get("spoof_suspected"):
        p["real_identity"] = p.get("real_identity", p["identity"])
        p["identity"] = f"Spoof Suspected ({p['real_identity']})"
    p["spoof_suspected"] = True
    p["spoof_reason"] = reason
    p["is_authorized"] = False
    p.pop("liveness_pending", None)
    name = p.get("name")
    if name and record_history:
        with _liveness_lock:
            st = _liveness_state.setdefault(name, _new_liveness_state())
            st["last_spoof"] = time.time()
            st["trust_until"] = 0.0


def set_pending(p, note):
    p["liveness_note"] = note
    p["liveness_pending"] = True
    p["real_identity"] = p.get("real_identity", p["identity"])
    p["identity"] = f"Unknown (Liveness Check: {p['real_identity']})"
    p["is_authorized"] = False


def apply_liveness_multi(p, p_reals, protect=False):
   
    if LIVENESS_MIN_SCORE <= 0 or not p_reals:
        return
    name = p.get("name") or str(p["identity"]).replace("(측면)", "")
    n = len(p_reals)
    med = float(np.median(p_reals))
    mn = float(min(p_reals))
    p["real_prob_median"] = med
    now_t = time.time()

    spoof_now, low_cnt, note = False, 0, ""
    with _liveness_lock:
        st = _liveness_state.setdefault(name, _new_liveness_state())
        if now_t - st["last"] > LIVENESS_WINDOW_SEC:
            st["low"] = 0
        st["last"] = now_t
        recent_spoof = (now_t - st["last_spoof"]) < LIVENESS_SPOOF_MEMORY_SEC
        trusted = (now_t < st["trust_until"]) and not recent_spoof

        pass_min = LIVENESS_MIN_SCORE
        suspect_below = min(LIVENESS_SUSPECT_BELOW, LIVENESS_MIN_SCORE)
        mode = "기본 기준"
        if recent_spoof:
            pass_min = max(LIVENESS_MIN_SCORE, LIVENESS_STRICT_SCORE)
            mode = f"최근 {LIVENESS_SPOOF_MEMORY_SEC:.0f}초 내 위조 의심 이력 -> 엄격 기준"
        elif protect and LIVENESS_MULTI_FACE_RELAX:
            pass_min = min(LIVENESS_MIN_SCORE_MULTI, LIVENESS_MIN_SCORE)
            suspect_below = 0.0
            mode = "보호 대상: 완화 기준"


        is_front = (p.get("pose") == "front")
        if p.get("pose") == "side":
            if LIVENESS_SIDE_MIN_SCORE > pass_min:
                pass_min = LIVENESS_SIDE_MIN_SCORE
                mode += f" + 측면 얼굴 -> 기준 {pass_min}"

        highs = sum(1 for x in p_reals if x >= pass_min)
        need = min(LIVENESS_MIN_AGREE, n)
        enough = n >= LIVENESS_MIN_VALID_FRAMES
        strict_ok = (not recent_spoof) or mn >= LIVENESS_MIN_SCORE

        # 1) 정식 통과 (통과 이력을 새로 부여)
        if enough and highs >= need and med >= pass_min and strict_ok:
            st["low"] = 0
            st["trust_until"] = now_t + LIVENESS_TRUST_SEC
            p["liveness_note"] = f"{mode}: {highs}/{n}프레임 통과, 중앙값 {med:.2f} >= {pass_min} -> 통과"
            return

        # 1-2)얼굴이 1프레임에서만 잡혔지만 매우 확실한 경우 (위조 의심 이력이 없을 때만, 통과 이력은 주지 않음)
        if (n == 1 and is_front and not recent_spoof and LIVENESS_SINGLE_PASS > 0
                and p_reals[0] >= max(pass_min, LIVENESS_SINGLE_PASS)):
            st["low"] = 0
            p["liveness_note"] = (f"{mode}: 1프레임만 확인됐지만 진짜 확률 {p_reals[0]:.2f} >= "
                                  f"{LIVENESS_SINGLE_PASS} -> 통과 (통과 이력 부여 안 함)")
            return

        # 2) 최근 통과 이력으로 통과 (이력은 연장하지 않음 -> 사진이 이력을 이어 가며 계속 통과하는 것 방지)
        if trusted and med >= LIVENESS_TRUST_MIN and mn >= LIVENESS_SUSPECT_BELOW:
            p["liveness_note"] = (f"최근 통과 이력: 중앙값 {med:.2f} >= {LIVENESS_TRUST_MIN}, "
                                  f"최솟값 {mn:.2f} >= {LIVENESS_SUSPECT_BELOW} -> 통과 (이력 연장 없음)")
            return

        # 3) 보류 또는 위조 의심 누적
        spoof_count = LIVENESS_SPOOF_COUNT
        if p.get("pose") == "side" and not (protect and LIVENESS_MULTI_FACE_RELAX):
            suspect_below = max(suspect_below, LIVENESS_SIDE_SPOOF_BELOW)
            spoof_count = min(spoof_count, LIVENESS_SIDE_SPOOF_COUNT)
        lows = sum(1 for x in p_reals if x < suspect_below)
        if lows * 2 > n:
            st["low"] += 1
            if st["low"] >= spoof_count:
                low_cnt = st["low"]
                st["low"] = 0
                spoof_now = True
            else:
                note = (f"{mode}: 낮은 점수 프레임 {lows}/{n} (중앙값 {med:.2f}), "
                        f"보류 (낮은 점수 누적 {st['low']}/{spoof_count})")
        else:
            if med >= pass_min:
                st["low"] = max(0, st["low"] - 1)
            if not enough:
                note = f"{mode}: 점수 있는 프레임 {n}장 < {LIVENESS_MIN_VALID_FRAMES}장 -> 보류"
            else:
                note = f"{mode}: {highs}/{n}프레임만 기준 {pass_min} 이상 (중앙값 {med:.2f}) -> 보류"

    if spoof_now:
        mark_spoof(p, f"진짜 확률 낮음 (중앙값 {med:.2f}, 낮은 점수 누적 {low_cnt}회)")
        return
    set_pending(p, note)



def match_faces(current_results, authorized_users):
    """DeepFace 결과 한 프레임 분을 DB와 대조해서 얼굴별 결과 리스트를 만듭니다."""
    out = []
    for face_data in current_results:
        area = face_data.get("facial_area", {})
        fx, fy, fw, fh = area.get("x", 0), area.get("y", 0), area.get("w", 0), area.get("h", 0)
        identity, min_dist, uid, is_auth, pose, dbg, quality, name = match_embedding_to_db(
            face_data["embedding"], authorized_users
        )
        out.append({
            "identity": identity, "distance": min_dist, "is_authorized": is_auth,
            "user_id": uid, "pose": pose, "debug": dbg, "quality": quality,
            "box": (fx, fy, fx + fw, fy + fh), "name": name,
        })
    return out


def face_not_detected_result():
    return {"identity": "Face Not Detected", "distance": 1.0, "is_authorized": False,
            "user_id": None, "pose": None, "debug": "", "quality": 0.0, "box": None, "name": None}


def collect_observations(base_face, base_i, per_frame, frames, spoof_by_frame):
 
    obs = []
    for i, fr in enumerate(per_frame):
        if fr is None:
            continue
        if i == base_i:
            face = base_face
        else:
            same = [o for o in fr["obs"] if o["is_authorized"] and o["name"] == base_face["name"]]
            if not same:
                continue
            face = max(same, key=lambda o: _box_iou(o["box"], base_face["box"]))
        model_real, score, err = antispoof_for_box(face["box"], spoof_by_frame.get(i))
        ratio, label, cnt = phone_overlap(face["box"], frames[i].get("phone_boxes"))
        obs.append({
            "frame": i, "box": face["box"], "model_real": model_real, "score": score,
            "p_real": to_real_prob(model_real, score), "err": err,
            "phone_ratio": ratio, "phone_label": label, "phone_count": cnt,
        })
    return obs


def _median_real(p):
    vals = [o["p_real"] for o in p.get("frame_obs", []) if o["p_real"] is not None]
    return float(np.median(vals)) if vals else None


def decide_authorized_face(p, protect):
    """인가자로 매칭된 얼굴 하나에 대해 화면 속 얼굴 / 안티스푸핑 / 진짜 확률 규칙을 적용합니다."""
    obs = p.get("frame_obs", [])
    if obs:
        top = max(obs, key=lambda o: o["phone_ratio"])
        p["phone_count"] = max(o["phone_count"] for o in obs)
        p["phone_ratio"] = top["phone_ratio"]
        p["phone_label"] = top["phone_label"]

    # 1) 화면형 물체 안의 얼굴 (한 프레임이라도)
    if PHONE_SCREEN_CHECK:
        hits = [o for o in obs if o["phone_ratio"] >= PHONE_FACE_INSIDE_RATIO]
        if hits:
            mark_spoof(p, f"화면형 물체({hits[0]['phone_label']}) 안의 얼굴 ({len(hits)}/{len(obs)}프레임)")
            return

    if not ANTI_SPOOF_ENABLED:
        return

    scored = [o for o in obs if o["p_real"] is not None]
    p["real_probs"] = [round(o["p_real"], 3) for o in scored]
    p["frames_used"] = len(obs)

    # 2) 모델이 확신을 갖고 '위조'라 한 프레임이 있으면 바로 위조 의심
    strong = [o for o in obs if o["model_real"] is False and (o["score"] is None or o["score"] >= SPOOF_STRONG_SCORE)]
    if strong:
        sc = strong[0]["score"]
        mark_spoof(p, f"안티스푸핑 위조 판정 (확신도 {'-' if sc is None else f'{sc:.2f}'})")
        return
    model_spoof = [o for o in scored if o["model_real"] is False and o["score"] >= SPOOF_MIN_SCORE]
    if len(model_spoof) >= LIVENESS_MIN_AGREE:
        mark_spoof(p, f"안티스푸핑 위조 판정 {len(model_spoof)}/{len(obs)}프레임")
        return

    # 3) 점수가 하나도 없으면 (검사 실패)
    if not scored:
        errs = ", ".join(sorted({o["err"] for o in obs if o["err"]})) or "알 수 없음"
        p["spoof_check"] = errs
        if ANTISPOOF_FAIL_CLOSED:
            set_pending(p, f"안티스푸핑 검사 실패({errs}) -> 보류")
        return

    # 4) 진짜 확률 다중 프레임 판정
    apply_liveness_multi(p, [o["p_real"] for o in scored], protect=protect)


DUP_IDENTITY_CHECK = True
DUP_STRANGER_GAP = 0.15   


def demote_duplicate_strangers(persons):
   
    groups = {}
    for p in persons:
        if p["is_authorized"] and p.get("box") is not None and p.get("name"):
            groups.setdefault(p["name"], []).append(p)
    for name, ps in groups.items():
        distinct = []
        for p in sorted(ps, key=lambda q: q["distance"]):
            if all(_box_iou(p["box"], q["box"]) < 0.3 for q in distinct):
                distinct.append(p)
        if len(distinct) < 2:
            continue
        best = distinct[0]
        for p in distinct[1:]:
            if p["distance"] - best["distance"] >= DUP_STRANGER_GAP:
                p["real_identity"] = p["identity"]
                p.update({"identity": "Unknown", "is_authorized": False, "user_id": None,
                          "name": None, "pose": None, "force_unauth": True,
                          "debug": p.get("debug", "") + f" | {name}와 중복, 거리 차 {p['distance'] - best['distance']:.3f} -> 다른 사람"})
                p.pop("frame_obs", None)


def flag_duplicate_identities(person_results):
    """같은 등록자가 한 프레임에 서로 다른 위치로 2명 이상 인가되면, 등록자와 거리가 가장 가까운 얼굴만 남기고 나머지를 위조 의심으로 표시"""
    if not DUP_IDENTITY_CHECK:
        return
    groups = {}
    for p in person_results:
        if p["is_authorized"] and p.get("box") is not None and p.get("name"):
            groups.setdefault(p["name"], []).append(p)
    for name, ps in groups.items():
        distinct = []
        for p in ps:
            if all(_box_iou(p["box"], q["box"]) < 0.3 for q in distinct):
                distinct.append(p)
        if len(distinct) < 2:
            continue

    
        keep = min(distinct, key=lambda q: q["distance"])
        for p in distinct:
            if p is not keep:
                mark_spoof(p, f"같은 사람({name})이 한 프레임에 {len(distinct)}명", record_history=False)


def demote_after_failed_claimant(persons):
    groups = {}
    for p in persons:
        if p.get("box") is not None and p.get("name") and not p.get("force_unauth"):
            groups.setdefault(p["name"], []).append(p)
    for name, ps in groups.items():
        distinct = []
        for p in sorted(ps, key=lambda q: q["distance"]):
            if all(_box_iou(p["box"], q["box"]) < 0.3 for q in distinct):
                distinct.append(p)
        if len(distinct) < 2 or distinct[0]["is_authorized"]:
            continue
        best = distinct[0]
        for p in distinct[1:]:
            if p["is_authorized"]:
                p["real_identity"] = p["identity"]
                p.update({"identity": "Unknown", "is_authorized": False, "user_id": None,
                          "name": None, "pose": None, "force_unauth": True,
                          "debug": p.get("debug", "") + f" | 더 가까운 {name} 얼굴이 인가되지 않아 -> 다른 사람"})


def analyze_frames(frames, represent_fn, verbose=True):
   
    if not frames:
        r = face_not_detected_result()
        r["status"] = classify_result(r)
        return [r], None, 0

    authorized_users, skipped = filter_junk_rows(get_authorized_user_embeddings())
    if skipped and verbose:
        print(f" [경고] 얼굴 특징이 안 뽑힌 불량 등록 사진 {len(skipped)}장은 판정에서 제외: {skipped}")

    # 1) 프레임마다 얼굴 추출 + DB 대조
    per_frame = []
    for idx, fr in enumerate(frames):
        try:
            res = represent_fn(fr["img"])
        except Exception as e:
            if verbose:
                print(f" [프레임 {idx + 1}/{len(frames)}] 얼굴 검출 실패 ({str(e)[:60]})")
            per_frame.append(None)
            continue
        obs = match_faces(res, authorized_users)
        informative = sum(1 for o in obs if o["quality"] >= JUNK_REJECT_DIST)
        if verbose:
            print(f" [프레임 {idx + 1}/{len(frames)}] 얼굴 {len(obs)}개 중 정상 특징 {informative}개")
        per_frame.append({"obs": obs, "informative": informative})

    valid_idx = [i for i, f in enumerate(per_frame) if f is not None and f["obs"]]
    if not valid_idx:
        if verbose:
            print(" [얼굴 인식 실패] 모든 프레임에서 얼굴을 찾을 수 없습니다.")
        r = face_not_detected_result()
        r["status"] = classify_result(r)
        return [r], frames[0]["img"], len(frames)

    # 2) 기준 프레임: 정상 얼굴이 가장 많은 프레임 (동수면 우선순위가 앞선 프레임)
    base_i = max(valid_idx, key=lambda i: (per_frame[i]["informative"], -i))

    # 3) 인가 얼굴이 있는 프레임마다 안티스푸핑 1회
    spoof_by_frame = {}
    if ANTI_SPOOF_ENABLED:
        for i in valid_idx:
            if any(o["is_authorized"] for o in per_frame[i]["obs"]):
                spoof_by_frame[i] = run_antispoof(frames[i]["img"])

    # 4) 기준 프레임의 얼굴을 사람 단위로 삼고, 인가 얼굴은 다른 프레임 관측을 모음
    persons = []
    for b in per_frame[base_i]["obs"]:
        p = dict(b)
        if b["is_authorized"]:
            p["frame_obs"] = collect_observations(b, base_i, per_frame, frames, spoof_by_frame)
        persons.append(p)

    demote_duplicate_strangers(persons)

    # 5) 보호 대상: 등록자 얼굴이 2명 이상이고, 모델이 모든 프레임에서 진짜라고 판단한 얼굴 중 진짜 확률이 가장 높은 1명
    protected = None
    auth_scored = [p for p in persons if p["is_authorized"] and _median_real(p) is not None]
    if LIVENESS_MULTI_FACE_RELAX and len(auth_scored) >= 2:
        cands = [p for p in auth_scored
                 if all(o["model_real"] for o in p["frame_obs"] if o["p_real"] is not None)]
        if cands:
            protected = max(cands, key=_median_real)

    # 6) 인가 얼굴 판정
    for p in persons:
        if p["is_authorized"]:
            decide_authorized_face(p, protect=(p is protected))

    demote_after_failed_claimant(persons)
    flag_duplicate_identities(persons)

    for p in persons:
        p["status"] = classify_result(p)
    return persons, frames[base_i]["img"], len(frames)

IGNORE_NO_FEATURES_IF_AUTHORIZED = True


def effective_statuses(person_results):
    statuses = [p["status"] for p in person_results]
    if not IGNORE_NO_FEATURES_IF_AUTHORIZED or "authorized" not in statuses:
        return statuses
    return [p["status"] for p in person_results
            if not (p["status"] == "uncertain" and str(p.get("identity", "")).startswith("Unknown (No Features)"))]


def ignored_note(person_results, statuses):
   
    n = len(person_results) - len(statuses)
    return f" (얼굴 식별 불가 {n}명은 인가자와 함께 있어 알림에서 제외)" if n > 0 else ""


def spoof_info(p):
    out = ""
    rp = p.get("real_probs")
    if rp:
        out += f" | 진짜 확률: 중앙값 {np.median(rp):.2f} (프레임별 {', '.join(f'{x:.2f}' for x in rp)})"
    elif p.get("spoof_check"):
        out += f" | 안티스푸핑: 검사 못함({p['spoof_check']})"
    if "phone_count" in p:
        lab = f"({p['phone_label']})" if p.get("phone_label") else ""
        out += f" | 화면형 물체 {p['phone_count']}개, 얼굴 겹침 {p['phone_ratio']:.2f}{lab}"
    if p.get("liveness_note"):
        out += f" | 진짜 확인: {p['liveness_note']}"
    if p.get("spoof_reason"):
        out += f" | 사유: {p['spoof_reason']}"
    return out


def status_label(p):
    st = p.get("status")
    if st == "authorized":
        return "인가자"
    if st == "spoof":
        return "위조 의심"
    if st == "uncertain":
        return "판정 보류"
    return "비인가자(침입자)"


def print_person_results(person_results):
    for p in person_results:
        label = status_label(p)
        if p["status"] == "authorized":
            head = f"  [최종 판정] 인가자 [{p['identity']}] 통과!"
        else:
            head = f" {label} [{p['identity']}]"
        print(f"{head} | 거리값: {p['distance']:.4f} | 품질 {p.get('quality', 0):.2f}{spoof_info(p)}")
        print(f"     └ {p.get('debug', '')}")


def api_results(person_results):
   
    out = []
    for p in person_results:
        med = p.get("real_prob_median")
        if med is None and p.get("real_probs"):
            med = float(np.median(p["real_probs"]))
        out.append({
            "identity": p["identity"], "distance": p["distance"], "is_authorized": p["is_authorized"],
            "pose": p.get("pose"), "status": p.get("status"),
            "is_real": p.get("status") == "authorized",
            "real_prob": None if med is None else round(med, 4),
            "frames_used": p.get("frames_used", 0),
        })
    return out


def save_debug_frame(img, person_results, prefix):
    if not DEBUG_KEEP_FRAMES or img is None:
        return
    os.makedirs(DEBUG_DIR, exist_ok=True)
    tag = "_".join(f"{p['identity']}-{p['distance']:.3f}" for p in person_results)
    tag = re.sub(r"[^0-9A-Za-z가-힣_.\-]", "", tag)[:80]
    out = os.path.join(DEBUG_DIR, f"{prefix}_{tag}.jpg")
    if isinstance(img, str):
        shutil.copy(img, out)
    else:
        cv2.imwrite(out, img)

analysis_lock = threading.Lock()
RECHECK_INTERVAL_SEC = 0.8
RECHECK_WINDOW_SEC = 15.0


def represent_faces(img):
    return DeepFace.represent(
        img_path=img, model_name="ArcFace",
        enforce_detection=True, detector_backend="mtcnn", align=True
    )


def collect_stream_frames(n, gap):
    frames, last_t = [], None
    deadline = time.time() + gap * n + 1.5
    while len(frames) < n and time.time() < deadline:
        with raw_frame_lock:
            f = raw_frame.copy() if raw_frame is not None else None
            t = raw_frame_time
        if f is not None and t != last_t:
            frames.append(f)
            last_t = t
            if len(frames) < n:
                time.sleep(gap)
        else:
            time.sleep(0.05)
    return frames


def recheck_once():
    with results_lock:
        snapshot = list(latest_person_results)
        age = time.time() - latest_event_time
    if not snapshot or age > RECHECK_WINDOW_SEC:
        return
    if not any(st in ("uncertain", "spoof") for st in effective_statuses(snapshot)):
        return

    imgs = collect_stream_frames(RECHECK_FRAMES, RECHECK_FRAME_GAP)
    if not imgs:
        return

    frames = []
    for img in imgs:
        try:
            pb = phone_boxes_from(run_yolo(img)) if PHONE_SCREEN_CHECK else []
        except Exception as e:
            print(f" [재확인] 화면형 물체 감지 실패 -> 건너뜀 ({str(e)[:60]})")
            pb = []
        frames.append({"img": img, "phone_boxes": pb})

    if not analysis_lock.acquire(blocking=False):
        return   
    try:
        person_results, base_img, _n = analyze_frames(frames, represent_faces, verbose=False)
    finally:
        analysis_lock.release()

    statuses = effective_statuses(person_results)
    if "uncertain" in statuses:
        update_latest_results(person_results, event=False)   # 화면만 갱신, 다음 주기에 다시 시도
        if not sharp_hold_escalated(person_results):
            return
        should_alert, reason = True, f"선명한 판정 보류가 {SHARP_HOLD_ESCALATE_SEC:.0f}초 이상 지속"
        stop_recheck()
    elif "spoof" in statuses:
        should_alert, reason = should_send_alert(statuses)
        update_latest_results(person_results, event=False)
        if not should_alert:
            print(f" [재확인] 위조 의심 계속 확인 중 ({reason})"
                  + "".join(spoof_info(p) for p in person_results if p.get("spoof_suspected")))
            if "쿨다운" in reason:
                stop_recheck()
            return
        stop_recheck()
    else:
        update_latest_results(person_results)
        should_alert, reason = should_send_alert(statuses)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if should_alert:
        evidence = os.path.join(RECEIVED_DIR, f"recheck_{ts}.jpg")
        cv2.imwrite(evidence, base_img)
        threading.Thread(target=send_discord_alert, args=(evidence, alert_title(statuses)), daemon=True).start()
        log_path = evidence
    else:
        log_path = "Deleted (Authorized)"
    for p in person_results:
        save_detection_log(p["user_id"], p["is_authorized"], log_path)
    save_debug_frame(base_img, person_results, f"{ts}_recheck")

    print(" -------------------------------------------------------")
    print(f" [재확인] 판정 보류였던 얼굴을 최신 프레임 {len(imgs)}장으로 다시 판정했습니다.")
    print_person_results(person_results)
    print(f" {'디스코드 알림 전송.' if should_alert else '알림 없음'} ({reason}){ignored_note(person_results, statuses)}")
    print(" =======================================================")


def recheck_loop():
    while True:
        time.sleep(RECHECK_INTERVAL_SEC)
        try:
            recheck_once()
        except Exception as e:
            print(f" [재확인 오류] {e}")

@app.post("/upload")
def receive_and_analyze(images: List[UploadFile] = File(...), timestamps: Optional[str] = Form(None)):

    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    t_start = time.time()

    print(f"\n=======================================================")
    print(f" 라즈베리파이로부터 수신완료 ({datetime.now().strftime('%H:%M:%S')})")
    if timestamps:
        try:
            ts_list = json.loads(timestamps)
            if len(ts_list) >= 2:
                gaps = [ts_list[i + 1] - ts_list[i] for i in range(len(ts_list) - 1)]
                print(f" 촬영 간격: {', '.join(f'{g:.2f}s' for g in gaps)}")
        except Exception:
            pass
    print(f"=======================================================")

    all_temp_paths = []
    is_person_detected = False
    frame_infos = []           # (사람 수, 선명도, 경로)
    phone_boxes_by_path = {}
    others_by_path = {}

    try:
        # 단계 1: 수신 프레임 저장 + YOLO (사람 / 화면형 물체)
        for i, file in enumerate(images):
            temp_path = os.path.join(RECEIVED_DIR, f"received_{now}_{i}.jpg")
            all_temp_paths.append(temp_path)
            with open(temp_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            results = run_yolo(temp_path)
            phone_boxes_by_path[temp_path] = phone_boxes_from(results) if PHONE_SCREEN_CHECK else []
            others_by_path[temp_path] = other_objects_from(results)

            frame_person_count = 0
            sharp_vals = []
            gray_img = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
            for result in results:
                for box in result.boxes:
                    if int(box.cls[0]) == 0 and float(box.conf[0]) >= PERSON_MIN_CONF:
                        is_person_detected = True
                        frame_person_count += 1
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        if gray_img is not None:
                            crop = gray_img[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
                            if crop.size > 0:
                                sharp_vals.append(float(cv2.Laplacian(crop, cv2.CV_64F).var()))

            if frame_person_count > 0:
                print(f" {i+1}번 사진: 사람 {frame_person_count}명 감지")
                frame_infos.append((frame_person_count,
                                    (sum(sharp_vals) / len(sharp_vals)) if sharp_vals else 0.0,
                                    temp_path))

        # 단계 2: 사람이 한 장도 없으면 종료
        if not is_person_detected or not frame_infos:
            print(" [결과] 모든 사진에 사람이 없습니다. 연산을 종료하고 파일을 폐기합니다.")
            for path in all_temp_paths:
                if os.path.exists(path):
                    os.remove(path)
            return {"is_person": False, "person_count": 0, "results": [], "timestamp": now}

       
        ranked_paths = [f[2] for f in sorted(frame_infos, key=lambda f: (-f[0], -f[1]))][:MULTI_FRAME_MAX]
        max_people = max(f[0] for f in frame_infos)
        print(f"  ArcFace 모델 구동 중... (프레임 {len(ranked_paths)}장 분석, 최대 {max_people}명 예상)")

        t_yolo = time.time()
        frames = [{"img": pth, "phone_boxes": phone_boxes_by_path.get(pth, [])} for pth in ranked_paths]
        with analysis_lock:
            person_results, base_path, n_frames = analyze_frames(frames, represent_faces, verbose=True)
        temp_path = base_path or ranked_paths[0]
        t_faces = time.time()

        print(f" [YOLO 기타 물체] {', '.join(others_by_path.get(temp_path, [])) or '없음'}")
        print(f" ⏱ YOLO {t_yolo - t_start:.2f}s | 얼굴분석+판정 {t_faces - t_yolo:.2f}s (프레임 {n_frames}장) | 합계 {t_faces - t_start:.2f}s")

        statuses = effective_statuses(person_results)
        any_unauthorized = any(st != "authorized" for st in statuses)
        should_alert, alert_reason = should_send_alert(
            statuses, sharp_hold=any(is_sharp_uncertain(p) for p in person_results))

        if should_alert:
            log_image_path = temp_path
        elif any_unauthorized:
            log_image_path = "Deleted (Pending)"
        else:
            log_image_path = "Deleted (Authorized)"
        for p in person_results:
            save_detection_log(p["user_id"], p["is_authorized"], log_image_path)

        update_latest_results(person_results)
        if "spoof" in statuses and (should_alert or "쿨다운" in alert_reason):
            stop_recheck()

        save_debug_frame(temp_path, person_results, now)

        print(f" -------------------------------------------------------")
        print_person_results(person_results)
        print(f" {'디스코드 알림 전송.' if should_alert else '알림 없음'} ({alert_reason}){ignored_note(person_results, statuses)}")
        print(f" =======================================================\n")

        if should_alert:
            threading.Thread(target=send_discord_alert, args=(temp_path, alert_title(statuses)), daemon=True).start()
            for path in all_temp_paths:
                if path != temp_path and os.path.exists(path):
                    os.remove(path)
        else:
            for path in all_temp_paths:
                if os.path.exists(path):
                    os.remove(path)

        return {
            "is_person": True,
            "person_count": len(person_results),
            "results": api_results(person_results),
            "timestamp": now
        }

    except Exception as server_err:
        print(f" [서버 에러] 파이프라인 내부 예외 발생: {server_err}")
        traceback.print_exc()  
        for path in all_temp_paths:
            if os.path.exists(path):
                os.remove(path)
        return {"is_person": False, "person_count": 0, "results": [], "timestamp": now}


# ---- 화면 표시 루프 --------------------------------------------------------------
def display_loop():
    placeholder = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(placeholder, "Waiting for stream...", (30, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    print(" 서버 화면 창이 열렸습니다. 종료하려면 창을 클릭한 뒤 'q'를 누르세요.")

    while True:
        with raw_frame_lock:
            frame_to_show = raw_frame.copy() if raw_frame is not None else placeholder.copy()
        with results_lock:
            is_fresh = (time.time() - latest_result_time) < RESULT_TTL_SEC
            results_snapshot = list(latest_person_results) if is_fresh else []
        if results_snapshot:
            frame_to_show = draw_boxes_on_frame(frame_to_show, results_snapshot)
        cv2.imshow(WINDOW_NAME, frame_to_show)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    server_thread = threading.Thread(
        target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000),
        daemon=True
    )
    server_thread.start()
    threading.Thread(target=recheck_loop, daemon=True).start()
    try:
        display_loop()
    except KeyboardInterrupt:
        print("\n 서버를 종료합니다. (Ctrl+C)")
    finally:
        cv2.destroyAllWindows()
