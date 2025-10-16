import cv2
import numpy as np
import time
from insightface.app import FaceAnalysis

class FaceRecognizer:
    def __init__(self, face_model="buffalo_l"):
        # تنظیم مدل و دستگاه اجرا (GPU یا CPU)
        self.face = FaceAnalysis(name=face_model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.face.prepare(ctx_id=0, det_size=(640, 640))
        self.ref_embedding = None

    def set_reference(self, ref_path):
        ref_img = cv2.imread(ref_path)
        faces = self.face.get(ref_img)
        if not faces:
            raise ValueError("❌ چهره مرجع یافت نشد.")
        self.ref_embedding = faces[0].embedding
        print("✅ چهره مرجع تنظیم شد.")

    def recognize(self, frame):
        if self.ref_embedding is None:
            raise ValueError("⚠️ ابتدا باید set_reference() را فراخوانی کنید.")

        # کوچک کردن فریم برای سرعت بیشتر
        frame_small = cv2.resize(frame, (640, 480))
        faces = self.face.get(frame_small)

        best_score = -1
        for f in faces:
            emb = f.embedding
            score = float(np.dot(self.ref_embedding, emb) /
                          (np.linalg.norm(self.ref_embedding) * np.linalg.norm(emb)))
            if score > best_score:
                best_score = score

        return best_score


def main():
    ref_path = r"C:\Users\ISATIS\Desktop\FaceDetectore\refrence.jpg"
    cam_url = "http://192.168.1.26:4747/video"

    cap = cv2.VideoCapture(cam_url)
    if not cap.isOpened():
        print("❌ خطا در اتصال به دوربین")
        return

    recognizer = FaceRecognizer()
    recognizer.set_reference(ref_path)

    best_score = -1
    best_time = None
    frame_count = 0

    print("🚀 شروع تشخیص... (برای خروج Ctrl+C را بزنید)")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % 5 == 0:  # هر ۵ فریم یک‌بار پردازش
                score = recognizer.recognize(frame)

                if score > best_score:
                    best_score = score
                    best_time = time.strftime("%Y-%m-%d %H:%M:%S")
                    print(f"🔥 نمره بهتر پیدا شد: {best_score:.2f} در {best_time}")

            # برای خروج دستی
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("⏹️ متوقف شد توسط کاربر.")

    cap.release()
    cv2.destroyAllWindows()

    # 📝 ذخیره در فایل log.txt
    if best_score > 0:
        with open("log.txt", "a", encoding="utf-8") as f:
            f.write(f"{best_time} | Best Score: {best_score:.3f}\n")
        print(f"✅ ثبت شد: {best_score:.2f} در log.txt")
    else:
        print("⚠️ هیچ چهره‌ای شناسایی نشد.")


if __name__ == "__main__":
    main()
