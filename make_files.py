import os

def sync_files():
    print("[make_files.py] 專案構建與維護指令腳本...")
    files = ["app.py", "index.html", "lightweight-charts.standalone.production.js"]
    for f in files:
        if os.path.exists(f):
            size = os.path.getsize(f)
            print(f"  ✓ {f} ({size} bytes)")
        else:
            print(f"  ⚠️ 警告: 缺少 {f}")

if __name__ == "__main__":
    sync_files()
