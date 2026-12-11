"""Start web app + Cloudflare quick tunnel (HTTPS). Prints the public URL."""
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
CF = shutil.which("cloudflared") or r"C:\Program Files (x86)\cloudflared\cloudflared.exe"
PORT = os.environ.get("PORT", "8000")

app = subprocess.Popen([sys.executable, str(ROOT / "app.py")], cwd=ROOT)
time.sleep(2)
tun = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
                       stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
url = None
try:
    for line in tun.stderr:
        if not url and (m := re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)):
            url = m.group(0)
            (ROOT / "public_url.txt").write_text(url, encoding="utf-8")
            print("\n" + "=" * 60 + f"\n  เปิดเว็บที่:  {url}\n  (ปิดหน้าต่างนี้ = ปิดระบบ)\n" + "=" * 60 + "\n", flush=True)
except KeyboardInterrupt:
    pass
finally:
    tun.terminate()
    app.terminate()
