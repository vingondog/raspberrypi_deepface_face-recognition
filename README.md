# 저비용 엣지 디바이스와 FastAPI 서버를 연동한 다중 인원 얼굴 인식 보안 시스템

Raspberry Pi 4가 움직임 감지와 영상 전송을 맡고, PC 서버(FastAPI)가 YOLOv8n, MTCNN·ArcFace, Fasnet 안티스푸핑으로
판정하는 얼굴인식 출입 보안 시스템입니다. 충남대학교 전파정보통신공학과 학사 졸업논문의 구현 코드입니다.

## 구성
- server.py : PC 서버 (사람 검출, 얼굴 매칭, 안티스푸핑, DB 기록, Discord 알림)
- client.py : 라즈베리파이 클라이언트 (움직임 감지, 영상 전송)

## 동작 흐름
라즈베리파이 → 서버(YOLOv8n 사람 검출 → MTCNN+ArcFace 얼굴 매칭 → Fasnet 안티스푸핑) → MySQL 기록 → Discord 알림

판정 상태: 인가 / 판정 보류 / 위조 의심 / 비인가

## 개발·시험 환경
| 구분 | 내용 |
|---|---|
| 서버 | Windows 11, Intel Core Ultra 5 226V, RAM 15.5GB (GPU 없이 CPU만 사용) |
| 서버 Python | 3.12.8 |
| 서버 라이브러리 | FastAPI 0.137.2, Uvicorn 0.49.0, Ultralytics 8.4.71, DeepFace 0.0.100 (TensorFlow 2.21.0, MTCNN 1.0.0), PyTorch 2.12.1, OpenCV 4.13.0.92, NumPy 2.4.6, PyMySQL 1.2.0 |
| DB | MySQL 8.0.46 |
| 클라이언트 | Raspberry Pi 4 (RAM 2GB), Logitech C920 웹캠(1280×720) |
| 클라이언트 Python | 3.13.5, OpenCV 4.13.0.92, requests 2.32.3 |

위 버전은 시험에 사용한 버전이며, 다른 버전은 동작을 확인하지 않았습니다.

## 서버 실행
1. Python 3.12 설치 후 라이브러리를 설치합니다.
   ```
   pip install fastapi uvicorn python-multipart opencv-python numpy scipy pillow requests pymysql deepface ultralytics
   ```
   (`yolov8n.pt`는 처음 실행할 때 Ultralytics가 자동으로 내려받습니다. 안티스푸핑에는 PyTorch가 필요합니다.)
2. MySQL에서 데이터베이스와 테이블을 만듭니다.
   ```sql
   CREATE DATABASE capstonedb CHARACTER SET utf8mb4;
   USE capstonedb;

   CREATE TABLE user (
       user_id INT PRIMARY KEY AUTO_INCREMENT,
       name VARCHAR(50) NOT NULL,
       embedding JSON NOT NULL,
       profile_image VARCHAR(255),
       pose VARCHAR(10) NOT NULL DEFAULT 'front',
       create_time DATETIME DEFAULT CURRENT_TIMESTAMP
   );

   CREATE TABLE detection_log (
       log_id INT PRIMARY KEY AUTO_INCREMENT,
       user_id INT NULL,
       event_time DATETIME DEFAULT CURRENT_TIMESTAMP,
       result BOOLEAN NOT NULL,
       image_path VARCHAR(255) NOT NULL,
       FOREIGN KEY (user_id) REFERENCES user(user_id)
   );
   ```
   user 테이블은 등록 사진 한 장이 한 행이며, pose는 정면(`front`) 또는 측면(`side`)입니다.
3. 환경변수를 설정합니다. 값은 코드에 직접 적지 않습니다.

   | 이름 | 설명 |
   |---|---|
   | `DISCORD_WEBHOOK` | 알림을 받을 Discord 웹훅 주소 (비워 두면 알림 없이 동작) |
   | `DB_HOST` | DB 주소 (기본 `localhost`) |
   | `DB_USER` | DB 계정 |
   | `DB_PASSWORD` | DB 비밀번호 |
   | `DB_NAME` | DB 이름 (기본 `capstonedb`) |

   Windows(PowerShell): `setx DB_USER "계정"` 등을 입력한 뒤 터미널을 다시 엽니다.
   Linux/macOS: `export DB_USER=계정`
4. 실행: `python server.py` (포트 8000)

서버는 `/upload`(분석용 3장), `/stream_frame`(표시용 스트리밍)로 요청을 받습니다.

## 클라이언트 실행 (Raspberry Pi)
- 준비물: Raspberry Pi 4, USB 웹캠, 서버와 같은 네트워크
- 라이브러리: `pip install opencv-python requests`
- `client.py` 7번째 줄 `SERVER_IP`를 서버 PC의 IP로 바꿉니다. (서버 PC에서 `ipconfig`로 IPv4 주소 확인)
  서버가 포트 8000을 쓰므로 Windows 방화벽에서 8000 포트 접속을 허용해야 합니다.
- 실행: `python client.py`

## 등록자 얼굴 등록
`enroll_from_frames.py`로 서버가 저장한 프레임에서 얼굴을 골라 DB에 등록합니다.
1. `server.py`의 `DEBUG_KEEP_FRAMES`를 `True`로 바꾸고, `debug_frames` 폴더를 비운 뒤 서버를 실행합니다.
2. 등록할 사람이 혼자 카메라 앞에서 20~30초 움직입니다. 정면은 고개를 조금씩, 측면은 좌우 30~45도로 천천히 돌립니다.
3. 서버를 끄고(Ctrl+C) 같은 폴더에서 실행합니다.
   `python enroll_from_frames.py 이름 --tag 영문태그` (정면)
   `python enroll_from_frames.py 이름 --tag 영문태그 --pose side` (측면)
4. 후보 목록을 확인하고 `y`를 누르면 `db` 폴더에 사진이 복사되고 DB에 등록됩니다.
5. 등록이 끝나면 `DEBUG_KEEP_FRAMES`를 `False`로 되돌립니다.
DB 접속 환경변수는 서버와 같습니다.

## 주의
- 이 저장소에는 등록자 얼굴 사진, DB 내용, Discord 웹훅 주소, DB 비밀번호가 포함되어 있지 않습니다.
- 얼굴은 생체정보이므로 등록자와 촬영 대상의 동의 없이 사용하지 마세요.
