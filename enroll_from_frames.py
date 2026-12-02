"""

사용 순서:
  0) server.py와 같은 폴더에 있는 debug_frames 폴더 안 파일을 전부 지웁니다. 
  1) 등록할 사람 혼자 카메라 앞에 20~30초 서서 움직입니다.
       정면 등록: 정면을 보며 고개를 아주 조금씩만 움직입니다.
       측면 등록: 고개를 좌우 30~45도로 천천히 돌립니다. (양쪽 눈이 다 보이게, 완전한 옆모습은 X)
     (움직임이 감지될 때마다 서버가 프레임을 debug_frames에 저장합니다. DEBUG_KEEP_FRAMES = True 상태여야 함)
  2) 서버를 끄고, 서버 폴더에서 실행:
       python enroll_from_frames.py 이름 --tag 등록이름                 (정면)
       python enroll_from_frames.py 이름 --tag 등록이름 --pose side     (측면)
   3) 후보 목록을 확인하고 y를 누르면 이 폴더의 db 폴더에 사진이 복사되고 DB에 등록됩니다.


"""
import argparse
import json
import os
import shutil
import time

import cv2
import numpy as np
import pymysql
from deepface import DeepFace
from scipy.spatial import distance as dist

MIN_QUALITY_FRONT = 0.80  # 정면: 쓰레기점 거리가 이 이상이어야 '특징이 잘 뽑힌 얼굴'
MIN_QUALITY_SIDE = 0.45   # 측면(3/4): 이 이상이어야 사람 구분에 쓸 수 있는 특징이 뽑힌 것 (0.30 미만은 서버가 판정 불가 처리)
MIN_FACE_WIDTH = 70       # 픽셀
OTHER_PERSON_MIN_DIST = 0.6
MIN_DIVERSITY_GAP = 0.05  # 이미 고른 프레임과 이 거리 이상 달라야 추가


def read_image(path):

    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def get_conn():
    return pymysql.connect(host=os.environ.get("DB_HOST", "localhost"),
                           user=os.environ.get("DB_USER", ""),
                           password=os.environ.get("DB_PASSWORD", ""),
                           db=os.environ.get("DB_NAME", "capstonedb"),
                           charset='utf8mb4', cursorclass=pymysql.cursors.DictCursor)


def select_diverse(cands, max_count, min_gap):
    """품질이 높은 순으로 보면서, 이미 고른 것과 거의 같은 프레임은 건너뛰고 최대 max_count개를 고릅니다."""
    chosen = []
    for c in sorted(cands, key=lambda x: -x["quality"]):
        if all(dist.cosine(c["embedding"], k["embedding"]) >= min_gap for k in chosen):
            chosen.append(c)
        if len(chosen) >= max_count:
            break
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="등록할 사람 이름 (예: 정민영)")
    ap.add_argument("--tag", required=True, help="파일 이름에 쓸 영문 태그 (예: minyoung)")
    ap.add_argument("--pose", choices=["front", "side"], default="front", help="front=정면, side=측면(3/4)")
        ap.add_argument("--folder", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug_frames"),
                    help="프레임이 저장된 폴더 (기본: 이 파일이 있는 폴더의 debug_frames)")
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--max", type=int, default=8)
    ap.add_argument("--dest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "db"),
                    help="등록 사진을 복사할 폴더 (기본: 이 파일이 있는 폴더의 db)")
    
    args = ap.parse_args()

    junk = DeepFace.represent(np.zeros((224, 224, 3), dtype=np.uint8), model_name="ArcFace",
                              enforce_detection=False)[0]["embedding"]

    others = []
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT name, embedding FROM user")
            for r in cur.fetchall():
                emb = json.loads(r["embedding"])
                if r["name"] != args.name and dist.cosine(emb, junk) >= 0.30:
                    others.append((r["name"], emb))
    finally:
        conn.close()

    print(f"프레임 폴더: {args.folder}")
    if not os.path.isdir(args.folder):
        print("이 폴더가 없습니다. server.py(서버)와 이 파일이 같은 폴더에 있는지, 서버를 한 번이라도 실행했는지 확인하세요.")
        return

    limit = time.time() - args.minutes * 60
    files = [os.path.join(args.folder, f) for f in os.listdir(args.folder)
             if f.lower().endswith(".jpg") and os.path.getmtime(os.path.join(args.folder, f)) >= limit]
    print(f"최근 {args.minutes:g}분 안에 저장된 프레임 {len(files)}장을 검사합니다...\n")
    if not files:
        print("저장된 프레임이 없습니다. 서버와 카메라를 켜고, 카메라 앞에서 움직이면 프레임이 저장됩니다.")
        return

    cands = []
    for path in sorted(files):
        name = os.path.basename(path)
        img = read_image(path)
        if img is None:
            print(f"  제외 {name}: 이미지 파일을 읽지 못함")
            continue
        try:
            res = DeepFace.represent(img_path=img, model_name="ArcFace", enforce_detection=True,
                                     detector_backend="mtcnn", align=True)
        except Exception as e:
            print(f"  제외 {name}: 얼굴 검출 실패 ({str(e)[:60]})")
            continue
        if len(res) != 1:
            print(f"  제외 {name}: 얼굴이 {len(res)}개 (혼자 서 있는 프레임만 사용)")
            continue
        emb = res[0]["embedding"]
        width = res[0]["facial_area"]["w"]
        quality = dist.cosine(emb, junk)
        if args.pose == "front":
            if quality < MIN_QUALITY_FRONT:
                print(f"  제외 {name}: 정면으로 쓰기엔 얼굴 특징이 약함(품질 {quality:.2f})")
                continue
        else:
            if quality < MIN_QUALITY_SIDE:
                print(f"  제외 {name}: 너무 많이 돌아가서 특징이 약함(품질 {quality:.2f}) - 각도를 줄여서 다시 촬영")
                continue
            if quality >= MIN_QUALITY_FRONT:
                print(f"  제외 {name}: 거의 정면임(품질 {quality:.2f}) - 정면 등록에 쓰세요")
                continue
        if width < MIN_FACE_WIDTH:
            print(f"  제외 {name}: 얼굴이 너무 작음({width}px)")
            continue
        clash = [(n, dist.cosine(emb, e)) for n, e in others if dist.cosine(emb, e) < OTHER_PERSON_MIN_DIST]
        if clash:
            n, d = min(clash, key=lambda x: x[1])
            print(f"  제외 {name}: 등록된 다른 사람({n})과 너무 가까움({d:.2f}) - 다른 사람이 찍혔을 수 있음")
            continue
        cands.append({"path": path, "quality": quality, "embedding": emb, "width": width})
        print(f"  후보 {name}: 품질 {quality:.2f}, 얼굴 폭 {width}px")

    chosen = select_diverse(cands, args.max, MIN_DIVERSITY_GAP)
    print(f"\n후보 {len(cands)}장 중 서로 다른 {len(chosen)}장을 골랐습니다.")
    if not chosen:
        print("등록할 프레임이 없습니다. 혼자 서서 정면을 보고 20초 정도 더 촬영해보세요.")
        return

    for i, c in enumerate(chosen, 1):
        print(f"  {i}. {os.path.basename(c['path'])} (품질 {c['quality']:.2f})")
    pose_label = "정면" if args.pose == "front" else "측면"
    if input(f"\n위 {len(chosen)}장을 '{args.name}' {pose_label} 사진으로 등록할까요? (y/n): ").strip().lower() != "y":
        print("취소했습니다.")
        return

    os.makedirs(args.dest, exist_ok=True)
    stamp = time.strftime("%m%d%H%M")
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            for i, c in enumerate(chosen, 1):
                target = os.path.join(args.dest, f"{args.tag}_{args.pose}cam{stamp}_{i}.jpg")
                shutil.copy(c["path"], target)
                cur.execute("INSERT INTO user (name, embedding, profile_image, pose) VALUES (%s, %s, %s, %s)",
                            (args.name, json.dumps(c["embedding"]), target, args.pose))
        conn.commit()
    finally:
        conn.close()
    print(f"\n{args.name}: {args.pose} {len(chosen)}장 등록 완료")


if __name__ == "__main__":
    main()
    