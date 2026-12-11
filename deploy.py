"""Update the cloud version (https://dialysis-manual-ai.onrender.com).

  .venv/Scripts/python deploy.py          # upload manuals+index to private HF dataset, push code, redeploy
  .venv/Scripts/python deploy.py --code   # code only (push to GitHub + redeploy)

Needs in .env: HF_TOKEN, GITHUB_TOKEN, RENDER_API_KEY.
Render does NOT auto-deploy (public repo without the Render GitHub app), so this script triggers it.
"""
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).parent
E = {k: (v or "").strip() for k, v in dotenv_values(ROOT / ".env").items()}
DATA_REPO = "pondv/dialysis-manual-data"
GIT_URL = "https://github.com/kkrmasterpond-netizen/dialysis-manual-ai.git"
SERVICE = "srv-dcdp2tq9lscs73fmes5g"
CODE = ["app.py", "search.py", "cases.py", "static", "requirements.txt", "Dockerfile", ".gitignore",
        "README.md", "ingest.py", "deploy.py", "start.py", "start.bat"]


def render(method, path, body=None):
    req = urllib.request.Request(f"https://api.render.com/v1{path}",
                                 json.dumps(body).encode() if body is not None else None,
                                 {"Authorization": "Bearer " + E["RENDER_API_KEY"], "Accept": "application/json",
                                  "Content-Type": "application/json"}, method=method)
    return json.load(urllib.request.urlopen(req))


if "--code" not in sys.argv:
    from huggingface_hub import HfApi
    print("1) uploading manuals + index -> HF dataset (private)")
    HfApi(token=E["HF_TOKEN"]).upload_folder(
        repo_id=DATA_REPO, repo_type="dataset", folder_path=str(ROOT),
        allow_patterns=["manuals/**", "index/**", "manifest.json"],
        delete_patterns=["manuals/**", "index/**"], commit_message="update manuals/index")

print("2) pushing code -> GitHub")
subprocess.run(["git", "add", *CODE], cwd=ROOT)
subprocess.run(["git", "-c", "user.name=pondv", "-c", "user.email=kkrmasterpond@gmail.com",
                "commit", "-qm", "update"], cwd=ROOT)
auth = base64.b64encode(f"x-access-token:{E['GITHUB_TOKEN']}".encode()).decode()
subprocess.run(["git", "-c", f"http.extraHeader=Authorization: Basic {auth}", "push", "-q", GIT_URL, "main"],
               cwd=ROOT, check=True)

print("3) redeploying on Render (~2-3 min)")
dep = render("POST", f"/services/{SERVICE}/deploys", {"clearCache": "do_not_clear"})
for _ in range(60):
    time.sleep(15)
    st = render("GET", f"/services/{SERVICE}/deploys/{dep['id']}")["status"]
    print("   ", st)
    if st in ("live", "build_failed", "update_failed", "canceled", "deactivated"):
        break
print("done -> https://dialysis-manual-ai.onrender.com")
