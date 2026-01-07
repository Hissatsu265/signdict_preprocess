import os

root_folder = "/workspace/signlang"  # folder mẹ

deleted_count = 0

# Duyệt từ trong ra ngoài để xóa đúng
for root, dirs, files in os.walk(root_folder, topdown=False):
    for d in dirs:
        folder_path = os.path.join(root, d)
        # Nếu folder rỗng
        if not os.listdir(folder_path):
            os.rmdir(folder_path)
            deleted_count += 1
            print(f"Deleted empty folder: {folder_path}")

print(f"Done. Total empty folders deleted: {deleted_count}")
