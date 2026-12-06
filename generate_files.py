import os

# 專案檔案生成與同步工具
def sync_files():
    print("[generate_files.py] 檢查與同步專案核心檔案...")
    files = ["app.py", "index.html", "lightweight-charts.standalone.production.js"]
    for f in files:
        if os.path.exists(f):
            size = os.path.getsize(f)
            print(f"  ✓ {f} ({size} bytes)")
        else:
            print(f"  ⚠️ 警告: 缺少 {f}")

if __name__ == "__main__":
    sync_files()