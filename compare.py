import os
import unicodedata
import shutil

def normalize_name(name):
    name = name.strip().lower()
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    return name

def get_all_subfolders(root_path):
    folder_set = set()
    for root, dirs, files in os.walk(root_path):
        for d in dirs:
            norm_name = normalize_name(d)
            folder_set.add(norm_name)
    return folder_set


path1 = "/workspace/video"      # folder mẹ 1
path2 = "/workspace/signlang"   # folder mẹ 2

folders_path1 = get_all_subfolders(path1)

deleted = []

for root, dirs, files in os.walk(path2, topdown=False):
    for d in dirs:
        norm_name = normalize_name(d)
        if norm_name in folders_path1:
            full_path = os.path.join(root, d)
            shutil.rmtree(full_path)
            deleted.append(full_path)
            print(f"Deleted: {full_path}")

print("\nTổng số folder đã bị xóa:", len(deleted))
