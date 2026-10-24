from urllib.parse import quote

import cv2

CAMERA_IP = "192.168.0.10"
CAMERA_PORT = 554
CAMERA_USER = "admin"
CAMERA_PASSWORD = "Admin15_202627"

# quote() экранирует специальные символы в пароле:
# например @, :, /, #.
encoded_password = quote(CAMERA_PASSWORD, safe="")

# 1/1 — основной поток.
# Для менее тяжёлого потока замените на 1/2.
rtsp_url = (
    f"rtsp://{CAMERA_USER}:{encoded_password}"
    f"@{CAMERA_IP}:{CAMERA_PORT}/1/1"
)

rtsp_url = "rtsp://admin:Admin15_202627@192.168.0.10:554/1/1"


# Явно используем FFmpeg как backend для RTSP.
capture = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
print(rtsp_url)

if not capture.isOpened():
    raise ConnectionError(
        "Не удалось подключиться к камере. "
        "Проверьте IP-адрес, пароль, RTSP-порт и доступность потока в VLC."
    )

print("Подключение к камере установлено")

while True:
    frame_received, frame = capture.read()

    if not frame_received:
        print("Не удалось получить очередной кадр")
        break

    cv2.imshow("Tiandy TC-H322N", frame)

    # Выход по клавише Q.
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

capture.release()
cv2.destroyAllWindows()