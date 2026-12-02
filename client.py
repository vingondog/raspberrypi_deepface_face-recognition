import os
import cv2
import requests
import time
import threading

# --- 설정 구간 ---
SERVER_IP = os.environ.get("SERVER_IP", "192.168.1.16")  # 서버 PC의 IP 주소
URL = f"http://{SERVER_IP}:8000/upload"
SEND_COOLDOWN = 3 
STREAM_URL = f"http://{SERVER_IP}:8000/stream_frame"
STREAM_INTERVAL = 0.1   # 10 FPS 목표 (필요하면 0.05~0.2 사이로 조정)
STREAM_JPEG_QUALITY = 60  # 화질보다 속도 우선 (분석용이 아니라 표시용이라 낮게 잡음)

last_send_time = 0
is_sending = False 


capture_lock = threading.Lock()

def send_thread(frames_list):
    """서버 전송을 담당하는 별도의 쓰레드 함수"""
    global last_send_time, is_sending
    try:
        # Multipart 폼 데이터로 3장의 이미지를 한 번에 묶어 보내기 위한 리스트
        multipart_data = []
        
        for i, frame in enumerate(frames_list):
            #해상도를 640x360으로 줄여서 전송 속도 극대화 (AI 인식엔 문제없음)
            frame_resized = cv2.resize(frame, (640, 360))
            _, img_encoded = cv2.imencode('.jpg', frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 80])
            
            # FastAPI에서 List[UploadFile]로 받을 수 있도록 키값을 'images'로 통일하여 패킹
            multipart_data.append(
                ('images', (f'image_{i}.jpg', img_encoded.tobytes(), 'image/jpeg'))
            )
        
        print(f" -> [스레드] 3장 일괄 전송 중... (서버 연산 대기)")
        
        response = requests.post(URL, files=multipart_data, timeout=20) 
        
     
        res_data = response.json()
        results = res_data.get('results', [])
        print(f"\n [서버 응답] 인원수: {res_data.get('person_count')} | 세부결과: {results}")
        
    except Exception as e:
        print(f"\n 전송 실패: {e}")
    finally:
        is_sending = False


def stream_loop():
    session = requests.Session()  
    while True:
        time.sleep(STREAM_INTERVAL)

        with capture_lock:
            frame = latest_captured_frame.copy() if latest_captured_frame is not None else None

        if frame is None:
            continue

        try:
            # 서버에서 그리는 박스 좌표와 해상도를 맞추기 위해 분석용과 동일하게 640x360으로 리사이즈
            frame_resized = cv2.resize(frame, (640, 360))
            _, img_encoded = cv2.imencode(
                '.jpg', frame_resized, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY]
            )
            session.post(
                STREAM_URL,
                data=img_encoded.tobytes(),
                headers={'Content-Type': 'image/jpeg'},
                timeout=2
            )
        except Exception as e:
           
            print(f"[스트리밍 전송 오류] {type(e).__name__}: {e}")


def run_monitor():
    global last_send_time, is_sending, latest_captured_frame
    
    webcam = cv2.VideoCapture(0)
    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    success, frame = webcam.read()
    if not success:
        print("카메라를 열 수 없습니다.")
        return

    first_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    first_gray = cv2.GaussianBlur(first_gray, (7, 7), 0) 
    background_avg = first_gray.astype("float32")

    print("감시 시스템 가동 중...")

    #스트리밍 전송 스레드 시작 (감시 루프와 독립적으로 계속 돌아감)
    threading.Thread(target=stream_loop, daemon=True).start()

    while True:
        success, current_frame = webcam.read()
        if not success: break

        # 스트리밍 스레드가 가져갈 수 있도록 최신 프레임을 공유 변수에 저장 (연산 거의 없음)
        with capture_lock:
            latest_captured_frame = current_frame

        current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        current_gray = cv2.GaussianBlur(current_gray, (7, 7), 0)

        cv2.accumulateWeighted(current_gray, background_avg, 0.03)
        background_res = cv2.convertScaleAbs(background_avg)

        frame_difference = cv2.absdiff(background_res, current_gray)
        motion_score = frame_difference.mean()
         
        if motion_score > 8: 
            current_time = time.time()
            
            if (current_time - last_send_time > SEND_COOLDOWN) and not is_sending:
                print(f" 움직임 감지! (점수: {motion_score:.2f}) - 서버 전송 시작")
                
                is_sending = True
                last_send_time = current_time
                
                captured_frames = []

                captured_frames.append(current_frame.copy())
                
                for _ in range(2):
                    time.sleep(0.1) # 0.1초 대기 후 다음 프레임 버퍼에서 읽기
                    success_next, next_frame = webcam.read()
                    if success_next:
                        captured_frames.append(next_frame.copy())
                    else:
                        # 간혹 캠 읽기에 실패하면 현재 프레임 복사본으로 대체하여 3장 채움
                        captured_frames.append(current_frame.copy())
                
                # 수집된 3장의 프레임 리스트를 전송 스레드로 넘겨 비동기 실행
                t = threading.Thread(target=send_thread, args=(captured_frames,))
                
                t.daemon = True
                t.start()

    webcam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_monitor()
