"""Dialysis manual assistant — FastAPI web app.

Run:  .venv/Scripts/python app.py   (serves http://127.0.0.1:8000)
Expose with HTTPS via Cloudflare Tunnel (see README.md).
"""
import asyncio
import json
import os
import re
import secrets
import time
from collections import defaultdict
from pathlib import Path

import bcrypt
import pymupdf
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.middleware.sessions import SessionMiddleware

from search import Searcher

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")
MANUALS = ROOT / "manuals"
PW_HASH = os.environ.get("APP_PASSWORD_HASH", "").encode()
SECRET = os.environ.get("SESSION_SECRET") or secrets.token_hex(32)
API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(SessionMiddleware, secret_key=SECRET, max_age=12 * 3600,
                   same_site="strict", https_only=os.environ.get("HTTPS_ONLY", "1") == "1")


def fetch_data():
    """On the cloud server: pull manuals + index from the private HF dataset repo."""
    repo = os.environ.get("DATA_REPO")
    if repo and not (ROOT / "index" / "chunks.pkl").exists():
        from huggingface_hub import snapshot_download
        print("Downloading manuals/index from", repo)
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(ROOT),
                          allow_patterns=["index/*", "manifest.json"], token=os.environ.get("HF_TOKEN"))


fetch_data()
searcher = Searcher()
_client = None
_model = None


# ---------------------------------------------------------------- Gemini
def gemini():
    global _client, _model
    if not API_KEY or API_KEY.startswith("PUT_"):
        raise HTTPException(503, "ยังไม่ได้ใส่ GEMINI_API_KEY ในไฟล์ .env")
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=API_KEY)
        _model = os.environ.get("GEMINI_MODEL", "").strip() or pick_model(_client)
        print("Using Gemini model:", _model)
    return _client, _model


def pick_model(client):
    """Newest stable 'flash' model that supports generateContent."""
    try:
        names = [m.name.split("/")[-1] for m in client.models.list()
                 if "generateContent" in (m.supported_actions or [])]
        bad = ("lite", "image", "tts", "live", "audio", "preview", "exp", "thinking", "embedding", "8b")
        cands = [n for n in names if "gemini" in n and "flash" in n and not any(b in n for b in bad)]
        if cands:
            ver = lambda n: [float(x) for x in re.findall(r"\d+(?:\.\d+)?", n)[:1]] or [0]
            return sorted(cands, key=lambda n: (ver(n), "latest" not in n, -len(n)))[-1]
    except Exception as e:  # noqa
        print("model list failed:", e)
    return "gemini-2.5-flash"


def call(contents, system, json_mode=False, temperature=0.2):
    from google.genai import types, errors
    client, model = gemini()
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                      response_mime_type="application/json" if json_mode else None)
    fallback = [m.strip() for m in os.environ.get("GEMINI_FALLBACK", "").split(",") if m.strip()]
    chain = [model] + [m for m in fallback if m != model]
    last = None
    for m in chain:  # try main model, then fallbacks when busy / out of quota / unavailable
        for attempt in range(2):
            try:
                return client.models.generate_content(model=m, contents=contents, config=cfg).text or ""
            except errors.APIError as e:
                last = e
                print(f"[gemini] {m} -> {e.code} {str(e.message)[:120]}")
                if e.code in (500, 503) and attempt == 0:
                    time.sleep(2)
                    continue
                if e.code in (404, 429, 500, 503):
                    break
                raise HTTPException(502, f"AI error: {e.message}")
    if last is not None and last.code == 429:
        raise HTTPException(429, "ใช้โควตา AI ฟรีครบแล้วชั่วคราว ลองใหม่อีกสักครู่")
    raise HTTPException(503, "ระบบ AI ของ Google ไม่ว่างชั่วคราว ลองใหม่อีกสักครู่")


PLAN_SYS = """You help technicians search Fresenius dialysis / water-treatment equipment manuals (written in English).
Devices in the library: {devices}.
Given the user's question (often Thai) and optional photo (machine screen, alarm, part, label), output JSON:
{{"devices": [subset of the library device names the question is about, [] if unclear],
 "seen_in_image": "exact text, alarm codes, numbers and part names visible in the photo, else ''",
 "queries": [3-5 short English search queries using terminology a service manual would use; include exact alarm codes/messages]}}"""

ANSWER_SYS = """You are a dialysis-machine manual assistant for a hemodialysis unit's nurses and biomedical technicians.
Rules:
- Answer ONLY from the provided manual excerpts. Cite every fact with [n] matching the excerpt numbers.
- If the excerpts don't contain the answer, say clearly in Thai that it was not found in the manuals and suggest what to search or who to contact (biomedical engineer / Fresenius service). Never guess values, settings, or procedures.
- Reply in clear, correctly spelled Thai (never mix in Chinese or other scripts). Keep English for alarm messages, menu names, part names, and codes exactly as written in the manual.
- Be practical: numbered steps, short. Mention which device/manual the info is for; if the excerpts are for a different model than asked, say so.
- Patient safety: when relevant, remind to follow unit protocol and that service-level work requires trained/authorized staff."""


# ---------------------------------------------------------------- auth
FAILS = defaultdict(list)


def ip(req: Request):
    fwd = req.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return req.headers.get("cf-connecting-ip") or fwd or (req.client.host if req.client else "?")


def authed(req: Request):
    return req.session.get("ok") is True


def need_auth(req: Request):
    if not authed(req):
        raise HTTPException(401, "กรุณาเข้าสู่ระบบ")


@app.middleware("http")
async def security_headers(request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "SAMEORIGIN"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Strict-Transport-Security"] = "max-age=31536000"
    resp.headers["X-Robots-Tag"] = "noindex, nofollow"
    return resp


@app.get("/login", response_class=HTMLResponse)
def login_page():
    return (ROOT / "static" / "login.html").read_text(encoding="utf-8")


@app.post("/login")
def login(request: Request, password: str = Form(...)):
    who, now = ip(request), time.time()
    FAILS[who] = [t for t in FAILS[who] if now - t < 900]
    if len(FAILS[who]) >= 5:
        return RedirectResponse("/login?e=locked", 303)
    if PW_HASH and bcrypt.checkpw(password.encode(), PW_HASH):
        request.session.clear()
        request.session["ok"] = True
        return RedirectResponse("/", 303)
    FAILS[who].append(now)
    time.sleep(1)
    return RedirectResponse("/login?e=1", 303)


@app.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", 303)


# ---------------------------------------------------------------- pages / api
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    if not authed(request):
        return RedirectResponse("/login", 303)
    return (ROOT / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/devices")
def devices(request: Request):
    need_auth(request)
    return {"devices": searcher.devices}


@app.post("/api/ask")
async def ask(request: Request, question: str = Form(""), devices: str = Form(""),
              history: str = Form("[]"), image: UploadFile | None = File(None)):
    need_auth(request)
    from google.genai import types
    question = question.strip()[:2000]
    img_part = None
    if image is not None and image.filename:
        data = await image.read()
        if len(data) > 8 * 1024 * 1024:
            raise HTTPException(413, "รูปใหญ่เกินไป")
        img_part = types.Part.from_bytes(data=data, mime_type=image.content_type or "image/jpeg")
    if not question and not img_part:
        raise HTTPException(400, "พิมพ์คำถามหรือแนบรูป")
    # blocking AI + search work runs in a worker thread so health checks stay responsive
    return await asyncio.to_thread(answer_question, question, devices, history, img_part)


def answer_question(question, devices, history, img_part):
    chosen = [d for d in json.loads(devices or "[]") if d in searcher.devices]
    try:
        hist = json.loads(history)[-4:]
    except Exception:
        hist = []
    hist_txt = "\n".join(f"{h.get('role')}: {str(h.get('text'))[:800]}" for h in hist)

    # 1) understand question/photo -> search plan
    q_for_plan = (f"Earlier conversation:\n{hist_txt}\n\n" if hist_txt else "") + \
                 f"User-selected device filter: {chosen or 'none'}\nQuestion: {question or '(photo only)'}"
    plan_raw = call([p for p in (img_part, q_for_plan) if p],
                    PLAN_SYS.format(devices=", ".join(searcher.devices)), json_mode=True, temperature=0)
    try:
        plan = json.loads(plan_raw)
    except Exception:
        plan = {"queries": [question], "devices": [], "seen_in_image": ""}
    devs = chosen or [d for d in plan.get("devices", []) if d in searcher.devices]
    queries = list(plan.get("queries") or []) + [question, plan.get("seen_in_image", "")]
    hits = searcher.search(queries, devs, k=8)
    if devs and len(hits) < 3:
        hits += searcher.search(queries, None, k=4)

    # 2) answer grounded on excerpts
    ctx = "\n\n".join(f"[{i+1}] {h['device']} — {h['doc_type']} — page {h['page']}\n{h['text']}"
                      for i, h in enumerate(hits))
    prompt = (f"Earlier conversation:\n{hist_txt}\n\n" if hist_txt else "") + \
        (f"Text/codes seen in the user's photo: {plan.get('seen_in_image')}\n" if img_part else "") + \
        f"Question: {question or 'ช่วยอธิบายสิ่งที่เห็นในรูปนี้และวิธีแก้ไขตาม manual'}\n\nManual excerpts:\n{ctx}"
    answer = call([p for p in (img_part, prompt) if p], ANSWER_SYS)

    sources = [{"n": i + 1, "device": h["device"], "doc_type": h["doc_type"], "file": h["file"],
                "page": h["page"], "snippet": h["text"][:300]} for i, h in enumerate(hits)]
    return {"answer": answer, "sources": sources, "devices_used": devs,
            "seen_in_image": plan.get("seen_in_image", "")}


def safe_pdf(file: str) -> Path:
    if file not in searcher.files:
        raise HTTPException(404)
    p = (MANUALS / file).resolve()
    if not p.exists() and os.environ.get("DATA_REPO"):  # cloud: fetch PDF on first use
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo_id=os.environ["DATA_REPO"], repo_type="dataset", filename=f"manuals/{file}",
                        local_dir=str(ROOT), token=os.environ.get("HF_TOKEN"))
    if MANUALS.resolve() not in p.parents or p.suffix.lower() != ".pdf" or not p.exists():
        raise HTTPException(404)
    return p


@app.get("/pdf/{file:path}")
def pdf(file: str, request: Request):
    need_auth(request)
    return FileResponse(safe_pdf(file), media_type="application/pdf",
                        headers={"Content-Disposition": "inline"})


@app.get("/page/{page}/{file:path}")
def page_png(page: int, file: str, request: Request):
    need_auth(request)
    doc = pymupdf.open(safe_pdf(file))
    if not 1 <= page <= len(doc):
        raise HTTPException(404)
    png = doc[page - 1].get_pixmap(dpi=110).tobytes("png")
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})


@app.exception_handler(HTTPException)
async def http_err(request, exc):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)),
                proxy_headers=True, forwarded_allow_ips=os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1"))
