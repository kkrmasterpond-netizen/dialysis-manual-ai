"""Deploy / update the cloud version on Hugging Face Spaces.

  .venv/Scripts/python deploy.py           # first deploy or full update (code + manuals + index)
  .venv/Scripts/python deploy.py --code    # code only

Needs HF_TOKEN (write) in .env. Manuals/index go to a PRIVATE dataset repo;
the Space itself holds only code. Secrets are set as Space secrets.
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")
TOKEN = os.environ["HF_TOKEN"].strip()
SPACE_NAME = os.environ.get("HF_SPACE_NAME", "dialysis-manual")
DATA_NAME = os.environ.get("HF_DATA_NAME", "dialysis-manual-data")

api = HfApi(token=TOKEN)
user = api.whoami()["name"]
space, data = f"{user}/{SPACE_NAME}", f"{user}/{DATA_NAME}"
code_only = "--code" in sys.argv

if not code_only:
    api.create_repo(data, repo_type="dataset", private=True, exist_ok=True)
    api.update_repo_settings(data, repo_type="dataset", private=True)
    print("uploading manuals + index ->", data, "(private)")
    api.upload_folder(repo_id=data, repo_type="dataset", folder_path=str(ROOT),
                      allow_patterns=["manuals/**", "index/**", "manifest.json"],
                      delete_patterns=["manuals/**", "index/**"],
                      commit_message="update manuals/index")

api.create_repo(space, repo_type="space", space_sdk="docker", private=False, exist_ok=True)
secrets = {
    "GEMINI_API_KEY": os.environ["GEMINI_API_KEY"],
    "APP_PASSWORD_HASH": os.environ["APP_PASSWORD_HASH"],
    "SESSION_SECRET": os.environ["SESSION_SECRET"],
    "HF_TOKEN": TOKEN,
}
for k, v in secrets.items():
    api.add_space_secret(space, k, v.strip())
variables = {"DATA_REPO": data,
             "GEMINI_MODEL": os.environ.get("GEMINI_MODEL", ""),
             "GEMINI_FALLBACK": os.environ.get("GEMINI_FALLBACK", "")}
for k, v in variables.items():
    api.add_space_variable(space, k, v or " ")

readme = f"""---
title: Dialysis Manual AI
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---
Private tool. Password required.
"""
api.upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md", repo_id=space, repo_type="space")
api.upload_folder(repo_id=space, repo_type="space", folder_path=str(ROOT),
                  allow_patterns=["app.py", "search.py", "requirements.txt", "Dockerfile", "static/*"],
                  commit_message="deploy app")
if not code_only:
    api.restart_space(space, factory_reboot=True)

host = f"https://{user}-{SPACE_NAME}.hf.space".lower().replace("_", "-")
(ROOT / "cloud_url.txt").write_text(host, encoding="utf-8")
print("Space:", f"https://huggingface.co/spaces/{space}")
print("URL  :", host)
