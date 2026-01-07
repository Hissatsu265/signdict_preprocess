import os

root_folder = "/workspace/signlang"   # folder gốc
target_name = "Wikisign_DGS"                # tên video cần xóa, không cần .mp4

deleted_count = 0

for root, dirs, files in os.walk(root_folder):
    for file in files:
        if file.lower() == f"{target_name.lower()}.mp4":
            file_path = os.path.join(root, file)
            os.remove(file_path)
            deleted_count += 1
            print(f"Deleted: {file_path}")

print(f"Done. Total deleted: {deleted_count}")
