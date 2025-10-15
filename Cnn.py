from ultralytics import YOLO
import cv2
import numpy as np
from insightface.app import FaceAnalysis

class FaceRecognizer:
    def __init__(self, face_model="buffalo_l"):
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


        frame_small = cv2.resize(frame, (640, 480))
        faces = self.face.get(frame_small)

        best_score, best_box = -1, None
        for f in faces:
            emb = f.embedding
            score = float(np.dot(self.ref_embedding, emb) /
                          (np.linalg.norm(self.ref_embedding) * np.linalg.norm(emb)))
            if score > best_score:
                best_score = score
                best_box = f.bbox.astype(int)

        if best_box is not None:
            x1, y1, x2, y2 = best_box
            cv2.rectangle(frame_small, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame_small, f"{best_score:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return frame_small


def main():
    ref_path = r"C:\Users\ISATIS\Desktop\FaceDetectore\refrence.jpg"
    cam_url = "http://192.168.1.26:4747/video"

    cap = cv2.VideoCapture(cam_url)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

    if not cap.isOpened():
        print("❌ خطا در اتصال به DroidCam")
        return

    recognizer = FaceRecognizer()
    recognizer.set_reference(ref_path)

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ فریم دریافت نشد.")
            break

        frame_count += 1
        if frame_count % 4 == 0:
            frame = recognizer.recognize(frame)

        cv2.imshow("Realtime Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
