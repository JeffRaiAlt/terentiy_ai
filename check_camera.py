from datetime import datetime
from pathlib import Path
from time import monotonic
from urllib.parse import quote

import cv2


#CAMERA_IP = "192.168.0.10"
CAMERA_IP = "192.168.0.71"
CAMERA_PORT = 554
#CAMERA_USER = "admin"
#CAMERA_PASSWORD = "Admin15_202627"
CAMERA_USER = "home_test"
CAMERA_PASSWORD = "sword27!"
SEGMENT_DURATION_SECONDS = 20
OUTPUT_DIRECTORY = Path("recordings")
FALLBACK_FPS = 25.0

#END="1/1"
END="stream1"

# quote() экранирует специальные символы в пароле:
# например @, :, /, #.
encoded_password = quote(CAMERA_PASSWORD, safe="")

# 1/1 — основной поток.
# Для менее тяжёлого потока замените на 1/2.
rtsp_url = (
    f"rtsp://{CAMERA_USER}:{encoded_password}"
    f"@{CAMERA_IP}:{CAMERA_PORT}/{END}"
)

# Явно используем FFmpeg как backend для RTSP.
capture = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)

if not capture.isOpened():
    raise ConnectionError(
        "Не удалось подключиться к камере. "
        "Проверьте IP-адрес, пароль, RTSP-порт и доступность потока в VLC."
    )

print("Подключение к камере установлено")
OUTPUT_DIRECTORY.mkdir(exist_ok=True)

fps = capture.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 1:
    fps = FALLBACK_FPS

frame_size = (
    int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
    int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = None
segment_started_at = None
preview_window_created = False


def start_segment():
    """Создаёт новый MP4-файл для очередного 20-секундного фрагмента."""
    filename = datetime.now().strftime("camera_%Y-%m-%d_%H-%M-%S.mp4")
    output_path = OUTPUT_DIRECTORY / filename
    video_writer = cv2.VideoWriter(
        str(output_path), fourcc, fps, frame_size,
    )
    if not video_writer.isOpened():
        raise RuntimeError(f"Не удалось открыть файл для записи: {output_path}")

    print(f"Запись начата: {output_path}")
    return video_writer

try:
    cv2.namedWindow("Tiandy TC-H322N", cv2.WINDOW_NORMAL)
    preview_window_created = True

    while True:
        frame_received, frame = capture.read()

        if not frame_received:
            print("Не удалось получить очередной кадр")
            break

        now = monotonic()
        if writer is None or now - segment_started_at >= SEGMENT_DURATION_SECONDS:
            if writer is not None:
                writer.release()
            #writer = start_segment()
            segment_started_at = now

        #writer.write(frame)
        cv2.imshow("Tiandy TC-H322N", frame)

        # Выход по клавише Q или закрытию окна камеры.
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        if cv2.getWindowProperty("Tiandy TC-H322N", cv2.WND_PROP_VISIBLE) < 1:
            break
except KeyboardInterrupt:
    print("Запись остановлена пользователем")
finally:
    if writer is not None:
        writer.release()
    capture.release()
    if preview_window_created:
        cv2.destroyAllWindows()
