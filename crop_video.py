import os
import cv2
import mediapipe as mp
import numpy as np
import gc
from typing import Tuple, List

# Tắt GPU để tránh lỗi thread
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'

class GestureVideoSegmenter:
    """Tự động cắt video chỉ lấy phần làm động tác, bỏ phần tay thả lỏng"""
    
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.mp_pose = mp.solutions.pose
        self.pose = None  # Khởi tạo lazy để tiết kiệm RAM
    
    def _init_pose(self):
        """Khởi tạo MediaPipe chỉ khi cần"""
        if self.pose is None:
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=0,  # Model nhẹ nhất
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
                enable_segmentation=False  # Tắt segmentation để nhẹ hơn
            )
    
    def analyze_hand_positions(self) -> Tuple[List[float], int]:
        """Phân tích vị trí tay trong video"""
        self._init_pose()
        
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        hand_heights = []
        frame_count = 0
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Resize để giảm tải (giữ tỷ lệ)
                height, width = frame.shape[:2]
                if width > 640:
                    scale = 640 / width
                    new_width = 640
                    new_height = int(height * scale)
                    frame = cv2.resize(frame, (new_width, new_height))
                
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.pose.process(rgb_frame)
                
                if results.pose_landmarks:
                    # Lấy vị trí cổ tay và vai
                    landmarks = results.pose_landmarks.landmark
                    left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
                    right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
                    left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
                    right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
                    
                    # Tính tỷ lệ vị trí tay so với vai (normalized)
                    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
                    wrist_y = (left_wrist.y + right_wrist.y) / 2
                    
                    # Giá trị càng âm = tay càng cao (trên vai)
                    relative_height = wrist_y - shoulder_y
                    hand_heights.append(relative_height)
                else:
                    # Không detect được -> giữ giá trị trước đó hoặc 0
                    hand_heights.append(hand_heights[-1] if hand_heights else 0)
                
                frame_count += 1
                
        finally:
            cap.release()
            if self.pose:
                self.pose.close()
                self.pose = None
            gc.collect()  # Giải phóng bộ nhớ
        
        return hand_heights, int(fps)
    
    def find_gesture_boundaries(self, hand_heights: List[float], 
                                smoothing_window: int = 5) -> Tuple[int, int]:
        """Tìm frame bắt đầu và kết thúc của động tác"""
        
        # Làm mượt data bằng moving average
        smoothed = np.convolve(
            hand_heights,
            np.ones(smoothing_window) / smoothing_window,
            mode='valid'
        )
        
        # Tính baseline (tay thả lỏng) = median của 20% đầu và cuối
        n = len(smoothed)
        baseline_start = np.median(smoothed[:n // 5])
        baseline_end = np.median(smoothed[-n // 5:])
        baseline = (baseline_start + baseline_end) / 2
        
        # Ngưỡng: tay phải cao hơn baseline một lượng đáng kể
        threshold = baseline - 0.15
        
        # Tìm điểm bắt đầu: tay bắt đầu đưa lên
        start_frame = 0
        for i in range(n):
            if smoothed[i] < threshold:
                start_frame = i
                break
        
        # Tìm điểm kết thúc: tay bắt đầu hạ xuống (từ cuối về)
        end_frame = n - 1
        for i in range(n - 1, -1, -1):
            if smoothed[i] < threshold:
                end_frame = i
                break
        
        # ĐIỀU CHỈNH: Bắt đầu muộn hơn 10 frame, kết thúc sớm hơn 5 frame
        start_frame = start_frame + 10
        end_frame = end_frame - 5
        
        # Đảm bảo không vượt quá giới hạn
        start_frame = max(0, min(n - 1, start_frame))
        end_frame = max(start_frame, min(n - 1, end_frame))
        
        return start_frame, end_frame
    
    def trim_video(self, output_path: str, start_frame: int, end_frame: int):
        """Cắt và lưu video"""
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_idx = 0
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                if start_frame <= frame_idx <= end_frame:
                    out.write(frame)
                
                frame_idx += 1
        finally:
            cap.release()
            out.release()
    
    def process(self, output_path: str):
        """Xử lý toàn bộ: phân tích và cắt video"""
        hand_heights, fps = self.analyze_hand_positions()
        start_frame, end_frame = self.find_gesture_boundaries(hand_heights)
        self.trim_video(output_path, start_frame, end_frame)
        
        return start_frame, end_frame, fps


def process_all_videos(root_folder: str):
    """Xử lý tất cả video trong thư mục và các thư mục con"""
    video_exts = (".mp4", ".avi", ".mov", ".mkv", ".webm")
    
    # Đếm tổng số video
    total_videos = sum(1 for root, dirs, files in os.walk(root_folder) 
                      for file in files if file.lower().endswith(video_exts))
    
    print(f"🎬 Tìm thấy {total_videos} video cần xử lý\n")
    
    processed = 0
    failed = 0
    
    for root, dirs, files in os.walk(root_folder):
        for file in files:
            if file.lower().endswith(video_exts):
                old_path = os.path.join(root, file)
                
                name, ext = os.path.splitext(file)
                new_name = name + "_process.mp4"
                new_path = os.path.join(root, new_name)
                
                print(f"[{processed + 1}/{total_videos}] Đang xử lý: {file}")
                
                try:
                    segmenter = GestureVideoSegmenter(old_path)
                    start, end, fps = segmenter.process(new_path)
                    
                    # Xóa file cũ sau khi xử lý thành công
                    os.remove(old_path)
                    
                    duration = (end - start) / fps
                    print(f"  ✓ Thành công! Độ dài: {duration:.2f}s (frame {start}-{end})")
                    print(f"  ✓ Đã xóa: {file}")
                    print(f"  ✓ Đã lưu: {new_name}\n")
                    
                    processed += 1
                    
                    # Giải phóng bộ nhớ sau mỗi video
                    del segmenter
                    gc.collect()
                    
                except Exception as e:
                    print(f"  ✗ LỖI: {e}\n")
                    failed += 1
                    
                    # Xóa file output nếu có lỗi
                    if os.path.exists(new_path):
                        os.remove(new_path)
    
    print(f"\n{'='*50}")
    print(f"📊 KẾT QUẢ:")
    print(f"  ✓ Thành công: {processed}/{total_videos}")
    print(f"  ✗ Thất bại: {failed}/{total_videos}")
    print(f"{'='*50}")


if __name__ == "__main__":
    root_folder = "/workspace/signlang"
    process_all_videos(root_folder)