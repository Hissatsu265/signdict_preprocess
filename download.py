import requests
import json
import os
from pathlib import Path
import time

def download_video(video_url, save_path):
    """Tải video từ URL và lưu vào file"""
    try:
        response = requests.get(video_url, stream=True, timeout=30)
        response.raise_for_status()

        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        return True
    except Exception as e:
        print(f"  ❌ Lỗi tải video: {e}")
        return False

def search_and_download_signlang(word, parent_folder):
    """Tìm kiếm và tải video sign language cho một từ"""

    # GraphQL endpoint
    url = "https://signdict.org/graphql-api"

    # GraphQL query
    query = """
    {
      search(word: "%s") {
        id
        text
        currentVideo {
          videoUrl
          license
          copyright
          originalHref
          user {
            name
          }
        }
      }
    }
    """ % word

    headers = {"Content-Type": "application/json"}
    body = {"query": query}

    try:
        # Gửi request
        response = requests.post(url, headers=headers, json=body, timeout=10)
        response.raise_for_status()
        data = response.json()

        # Kiểm tra có kết quả không
        if 'data' not in data or 'search' not in data['data']:
            print(f"⚠️  '{word}': Không có dữ liệu")
            return

        results = data['data']['search']

        if not results:
            print(f"⚠️  '{word}': Không tìm thấy video")
            return

        print(f"\n📝 '{word}': Tìm thấy {len(results)} kết quả")

        # Duyệt qua từng kết quả
        for item in results:
            text = item.get('text', 'unknown')
            video_info = item.get('currentVideo')

            if not video_info or not video_info.get('videoUrl'):
                continue

            video_url = video_info['videoUrl']
            user_name = video_info.get('user', {}).get('name', 'unknown')

            # Tạo folder con với tên là text
            text_folder = os.path.join(parent_folder, text)
            os.makedirs(text_folder, exist_ok=True)

            # Tạo tên file từ user name
            # Làm sạch tên file (loại bỏ ký tự đặc biệt)
            clean_user_name = "".join(c for c in user_name if c.isalnum() or c in (' ', '-', '_')).strip()
            clean_user_name = clean_user_name.replace(' ', '_')

            video_filename = f"{clean_user_name}.mp4"
            video_path = os.path.join(text_folder, video_filename)

            # Kiểm tra nếu file đã tồn tại
            if os.path.exists(video_path):
                print(f"  ⏭️  '{text}/{video_filename}' đã tồn tại, bỏ qua")
                continue

            # Tải video
            print(f"  ⬇️  Đang tải '{text}/{video_filename}'...")
            if download_video(video_url, video_path):
                print(f"  ✅ Đã lưu: {video_path}")

            # Delay nhỏ để tránh quá tải server
            time.sleep(0.5)

    except Exception as e:
        print(f"❌ Lỗi khi xử lý '{word}': {e}")

def main(parent_folder):
    """Hàm chính: tìm kiếm và tải video từ A-Z"""

    # Tạo folder mẹ nếu chưa có
    os.makedirs(parent_folder, exist_ok=True)
    print(f"📁 Folder lưu trữ: {parent_folder}\n")
    print("=" * 60)

    # Duyệt qua tất cả chữ cái từ A-Z
    for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
        print(f"\n🔤 Đang xử lý chữ cái: {letter}")
        search_and_download_signlang(letter, parent_folder)

        # Delay giữa các request để tránh quá tải
        time.sleep(1)

    print("\n" + "=" * 60)
    print("✨ Hoàn thành!")

# ===== CHẠY CHƯƠNG TRÌNH =====
if __name__ == "__main__":
    # Thay đổi đường dẫn folder mẹ tại đây
    PARENT_FOLDER = "/workspace/videosigndict"

    main(PARENT_FOLDER)