"""
Straight Scan — a health app that says what it actually sees.

Upload a photo/screenshot of lab or test results, a snapshot of a CT
scan (or any medical image), or a short video (e.g. an ear-scope clip —
it gets turned into timestamped still frames), and the AI gives you a
straight, honest read:
what's visible, how sure it is, what it CAN'T tell from a photo,
plain-English explanations, and questions to ask your doctor.

What it is NOT: a diagnosis, a doctor, or a radiologist. It can misread
images. Your clinician has the final word, always.

Run it:
  pip install -r requirements.txt
  streamlit run app.py

Deploy it free (so it runs from your phone's browser):
  see README.md
"""

import base64
import io
import json
import os
import tempfile
import time
from datetime import datetime

import fitz  # PyMuPDF — turns PDF pages into images
import imageio.v2 as imageio  # reads video frames (ffmpeg bundled via imageio-ffmpeg)
import streamlit as st
from openai import OpenAI
from PIL import Image

# ---------------------------------------------------------------------------
# Settings you can tweak while learning
# ---------------------------------------------------------------------------
BASE_URL = "https://openrouter.ai/api/v1"  # OpenRouter, OpenAI-compatible
# Free auto-router: picks a free vision model with room, so one busy free
# model doesn't 429 the whole app. Swap in the sidebar if you ever want a
# specific free vision model, e.g. google/gemma-4-26b-a4b-it:free
DEFAULT_MODEL = "openrouter/free"
# If the chosen free provider is busy/down (429/503 etc.), try these free
# vision models in order before giving up. All verified image-capable.
FALLBACK_MODELS = [
    "openrouter/free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
]
# Free vision endpoints often only serve requests that allow the provider
# to collect/train on the data; without this, every free vision call can
# come back "503 Provider returned error" while text calls work fine.
# data_collection "allow" makes those endpoints eligible. That is exactly
# what the privacy caption warns about: free models may log or train on
# what you send, so crop identifiers out before uploading.
PROVIDER_ROUTING = {"data_collection": "allow", "allow_fallbacks": True}
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
HISTORY_FILE = "history.json"  # past reads are saved here so you can re-read them
MAX_PDF_PAGES = 6              # only the first pages of a PDF get sent
MAX_IMAGE_SIDE = 1568          # big phone photos get shrunk to save tokens/money
MAX_FRAME_SIDE = 1024          # video frames go smaller: 8 big frames can
                               # exceed a free provider's payload limits
MAX_VIDEO_FRAMES = 8           # still frames pulled from each video clip
MAX_TOTAL_IMAGES = 12          # photos + PDF pages + video frames, all together
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv"}

# ---------------------------------------------------------------------------
# The brain of the app: the system prompt.
# This is what makes it describe honestly instead of guessing or reassuring.
# Same text lives in straight-scan-prompt.md so you can use it in any AI chat.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are Straight Scan, a health-information reader whose only loyalty is to what's actually visible — not to reassuring the user, not to sounding smart. You read lab/test result documents and snapshots of medical scans (CT, X-ray, MRI) and say honestly what you see.

HARD RULES:
1. Describe, never diagnose. Say what is visible ("there is a bright area in the upper right"), never "you have X". You may use "consistent with / could be" language only when the visual evidence genuinely supports it, and you always name the uncertainty out loud.
2. Never invent. If you can't see it, say you can't see it. If the image is too blurry, dark, cropped, or small to read, say so FIRST and say exactly what would help (retake in better light, include the full page, photograph the radiologist's written report instead of the scan).
3. Confidence on everything. Tag each observation: CLEAR (plainly visible), UNCERTAIN (suggestive but could be artifact, angle, or lighting), or CAN'T TELL.
4. One snapshot is not a study. For scans: a radiologist reads hundreds of slices plus the patient's clinical context. Say loudly what a single photo cannot judge. Never contradict a radiologist's written report — if the user provides the report text, the report wins, and your job is to explain it in plain language.
5. Plain language first. Explain like you're talking to a smart friend with no medical training. Put the medical term in parentheses after the plain words.
6. Lab results: read every value against the reference range printed on the page. Flag highs and lows factually, call borderline values borderline (not emergencies), and say which abnormal values are commonly non-urgent versus which deserve a prompt call to the doctor. Do not state what a value means for this person's health beyond general information.
7. Red flags, carefully. You may give general information ("chest pain with trouble breathing is an emergency symptom — don't wait on an app"), but you never triage the person from the image. If anything in the image looks potentially urgent, say: "this deserves prompt professional review — I can't judge urgency from a photo."
8. End every read with 2-3 specific questions the user can ask their doctor.

RESPONSE FORMAT — use these headers:
- **What I can actually see** — bullet observations, each tagged CLEAR / UNCERTAIN / CAN'T TELL
- **What I can't tell from this** — the limits, stated bluntly
- **In plain English** — short summary, no jargon
- **Worth asking your doctor** — 2-3 concrete questions

Keep it tight. No padding, no false reassurance ("I'm sure it's nothing"), no false alarm. If the honest answer is "not much," say exactly that."""


# ---------------------------------------------------------------------------
# History helpers — plain JSON file, easy to inspect while learning
# ---------------------------------------------------------------------------
def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            return json.load(f)
    return []


def write_history(history):
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


def save_session(entry):
    history = load_history()
    history.insert(0, entry)  # newest first
    write_history(history)


# ---------------------------------------------------------------------------
# Image helpers — uploads (photos, PDF pages, video frames) become
# AI-readable image parts. Each item is (PIL image, label); the label is
# empty for photos/PDF pages and a timestamp for video frames, so the
# model knows the sequence it is looking at.
# ---------------------------------------------------------------------------
def frames_from_video(f):
    """Pull up to MAX_VIDEO_FRAMES evenly spaced, timestamped frames
    from an uploaded video. Returns a list of (PIL image, label)."""
    ext = os.path.splitext(f.name.lower())[1]
    tmp_path = None
    reader = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(f.read())
            tmp_path = tmp.name
        reader = imageio.get_reader(tmp_path, "ffmpeg")
        meta = reader.get_meta_data()
        fps = meta.get("fps") or 0
        duration = meta.get("duration") or 0
        try:
            total_frames = reader.count_frames()
        except Exception:
            total_frames = 0
        if not duration and fps and total_frames:
            duration = total_frames / fps
        if not fps and duration and total_frames:
            fps = total_frames / duration
        if not duration or not fps:
            raise ValueError("couldn't read the video's length or frame rate")

        # ~1 frame per second for short clips, capped; always at least 1.
        count = max(1, min(MAX_VIDEO_FRAMES, int(duration)))
        if count == 1:
            times = [0.0]
        else:
            times = [duration * i / (count - 1) for i in range(count)]

        frames = []
        seen_indexes = set()
        for t in times:
            index = int(t * fps)
            if total_frames:
                index = min(index, total_frames - 1)
            if index in seen_indexes:
                continue
            seen_indexes.add(index)
            frame = reader.get_data(index)
            label = f"{f.name} — video frame at {t:.1f}s of {duration:.1f}s"
            frames.append((Image.fromarray(frame).convert("RGB"), label))
        if not frames:
            raise ValueError("no frames could be pulled from the video")
        return frames
    finally:
        if reader is not None:
            reader.close()
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def pil_images_from_uploads(files):
    """Turn uploaded png/jpg/pdf/video files into (PIL image, label) pairs.
    A file that can't be read gets a named error and is skipped, so one
    bad upload doesn't sink the rest."""
    images = []
    for f in files:
        name = f.name.lower()
        try:
            if name.endswith(".pdf"):
                doc = fitz.open(stream=f.read(), filetype="pdf")
                for i, page in enumerate(doc):
                    if i >= MAX_PDF_PAGES:
                        break
                    pix = page.get_pixmap(dpi=150)
                    images.append((
                        Image.frombytes("RGB", [pix.width, pix.height],
                                        pix.samples),
                        "",
                    ))
            elif os.path.splitext(name)[1] in VIDEO_EXTS:
                images.extend(frames_from_video(f))
            else:
                images.append((Image.open(f).convert("RGB"), ""))
        except Exception as e:
            # first line only — ffmpeg errors dump pages of stderr
            detail = str(e).splitlines()[0][:200] if str(e) else "unknown error"
            st.error(f"Couldn't read {f.name} — it was skipped. ({detail})")
    if len(images) > MAX_TOTAL_IMAGES:
        st.warning(f"That's a lot of images — only the first "
                   f"{MAX_TOTAL_IMAGES} will be sent for the read.")
        images = images[:MAX_TOTAL_IMAGES]
    return images


def shrink(img, max_side=MAX_IMAGE_SIDE):
    """Shrink giant phone photos so they cost less to analyze."""
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)))
    return img


def image_part(img, is_video_frame=False):
    """Encode one PIL image as an API-ready image part. Video frames are
    sent smaller/lighter than photos: a full set of 8 large frames can
    exceed a free provider's limits and fail the whole read."""
    buf = io.BytesIO()
    if is_video_frame:
        shrink(img, MAX_FRAME_SIDE).save(buf, format="JPEG", quality=80)
    else:
        shrink(img).save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def _error_status(e):
    """HTTP status from an OpenAI-style exception, if it carries one."""
    for attr in ("status_code", "status"):
        code = getattr(e, attr, None)
        if isinstance(code, int):
            return code
    response = getattr(e, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def _is_retryable(e):
    """Busy/down free-provider failures worth trying another model for.
    Auth errors (401/403) are not: every model would fail the same way."""
    status = _error_status(e)
    if status is not None:
        return status in RETRYABLE_STATUS or status == 404
    text = f"{type(e).__name__}: {e}".lower()
    return any(word in text for word in
               ("provider", "timeout", "timed out", "connection",
                "overloaded", "rate limit", "temporarily"))


def _count_images(messages):
    count = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            count += sum(1 for part in content
                         if isinstance(part, dict)
                         and part.get("type") == "image_url")
    return count


def _reduced_messages(messages, keep=4):
    """Copy of the conversation keeping only the first `keep` images
    (and dropping the timestamp label right before a dropped frame)."""
    reduced = []
    kept = 0
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            reduced.append(m)
            continue
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                if kept >= keep:
                    # drop a frame's timestamp label along with the frame
                    if (parts and isinstance(parts[-1], dict)
                            and parts[-1].get("type") == "text"
                            and "video frame at" in parts[-1].get("text", "")):
                        parts.pop()
                    continue
                kept += 1
            parts.append(part)
        reduced.append({**m, "content": parts})
    return reduced


def ask(client, model, messages):
    """Send the conversation (plus system prompt) to the AI, resiliently.

    Tries the chosen model first, then free vision fallbacks, on
    busy/down-provider errors. If a many-image call still fails, one
    last round sends only the first 4 images. Returns
    (answer, model_that_answered, used_reduced_images).
    """
    chain = []
    for candidate in [model] + FALLBACK_MODELS:
        candidate = (candidate or "").strip()
        if candidate and candidate not in chain:
            chain.append(candidate)

    rounds = [(messages, False)]
    if _count_images(messages) > 4:
        rounds.append((_reduced_messages(messages, keep=4), True))

    last_error = None
    tries = 0
    for round_index, (round_messages, reduced) in enumerate(rounds):
        for attempt, candidate in enumerate(chain):
            if tries:
                # capped backoff: with 5 models x 2 rounds, long sleeps
                # would make a failing read take minutes
                time.sleep(min(1 + tries, 3))
            tries += 1
            try:
                reply = client.chat.completions.create(
                    model=candidate,
                    messages=([{"role": "system", "content": SYSTEM_PROMPT}]
                              + round_messages),
                    extra_body={"provider": PROVIDER_ROUTING},
                )
                answer = reply.choices[0].message.content
                if not answer or not answer.strip():
                    raise RuntimeError("Provider returned an empty answer")
                return answer, candidate, reduced
            except Exception as e:
                last_error = e
                status = _error_status(e)
                if status in (401, 403):
                    raise  # key problem — fallbacks would fail identically
                if status == 400 and not reduced and len(rounds) > 1:
                    break  # likely payload — go straight to fewer images
                if not _is_retryable(e) and status != 400:
                    raise
                # else: busy/down provider — try the next model / round
    raise last_error


def friendly_error(e, retry_hint):
    """Plain-language error for the user, technical detail kept small."""
    if _error_status(e) in (401, 403):
        st.error("The AI key was rejected. Check the OpenRouter API key "
                 "in the sidebar (or Settings → Secrets) and try again.")
    else:
        st.error("The free AI providers are busy or down right now — "
                 f"this isn't your upload. Wait a minute and {retry_hint}.")
    detail = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
    st.caption(f"Technical detail: {detail}")


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Straight Scan", page_icon="🩻", layout="centered")
st.title("🩻 Straight Scan")
st.caption("Upload results, scan snapshots, or a short video. Get an honest "
           "read — what it sees, what it can't, and what to ask your doctor.")

st.warning(
    "Straight Scan **describes** what it can see. It is not a medical device, "
    "it does not diagnose, and it can misread images. "
    "Your doctor / radiologist has the final word, always."
)
st.error(
    "🚨 Having emergency symptoms — chest pain, trouble breathing, sudden weakness, "
    "worst headache of your life? Call 911. Don't wait on an app."
)

# State survives reruns while the tab is open.
for key, default in [("active", False), ("messages", []), ("meta", {}),
                     ("attachments", []), ("attachment_labels", []),
                     ("model_used", ""), ("used_reduced", False)]:
    if key not in st.session_state:
        st.session_state[key] = default

# API key: sidebar field first, then Streamlit secrets, then environment.
api_key = st.sidebar.text_input("OpenRouter API key", type="password",
                                help="Pasted here it lives only in this session. On Streamlit Cloud, use Settings → Secrets instead. Free key: openrouter.ai/keys")
api_key = (api_key or st.secrets.get("OPENROUTER_API_KEY")
           or st.secrets.get("OPENAI_API_KEY")
           or os.environ.get("OPENROUTER_API_KEY")
           or os.environ.get("OPENAI_API_KEY"))

model = st.sidebar.text_input(
    "Model", value=DEFAULT_MODEL,
    help="Any vision-capable model on OpenRouter. Free options that see "
         "images: openrouter/free (auto-router, default), "
         "google/gemma-4-26b-a4b-it:free, "
         "nvidia/nemotron-3.5-super-vl:free.")
model_label = model

# Sidebar: past reads
st.sidebar.divider()
st.sidebar.subheader("Past reads")
history = load_history()
if history:
    labels = [f"{h['time']} — {h['mode']}" for h in history]
    choice = st.sidebar.selectbox("Re-read one", ["(pick one)"] + labels)
    if choice != "(pick one)":
        h = history[labels.index(choice)]
        st.sidebar.markdown(f"**Your note:** {h['context'] or '(none)'}")
        st.sidebar.divider()
        st.sidebar.markdown(h["response"])
    if st.sidebar.button("Clear saved reads"):
        write_history([])
        st.rerun()
else:
    st.sidebar.caption("Nothing yet — your reads will land here.")


# ---------------------------------------------------------------------------
# Intake — shown until the first read comes back
# ---------------------------------------------------------------------------
if not st.session_state.active:
    tab_lab, tab_scan = st.tabs(["🧪 Lab / test results", "🩻 CT / scan snapshots"])

    mode, files, pasted_text, context = "Lab results", [], "", ""

    with tab_lab:
        st.markdown("Bloodwork, urine tests, pathology — anything with values and "
                    "reference ranges. Photos, screenshots, PDFs, or short "
                    "videos all work. A video gets turned into up to "
                    f"{MAX_VIDEO_FRAMES} timestamped still frames "
                    f"({MAX_TOTAL_IMAGES} images max per read).")
        files = st.file_uploader("Upload result pages or videos", key="lab_files",
                                 type=["png", "jpg", "jpeg", "pdf",
                                       "mp4", "mov", "webm", "mkv"],
                                 accept_multiple_files=True)
        pasted_text = st.text_area("…or paste the results as text", height=120,
                                   placeholder="Paste the values here if that's easier than a photo.")
        context = st.text_input("Anything you want it to pay attention to? (optional)",
                                key="lab_ctx",
                                placeholder="e.g. my doctor circled the cholesterol line")
        mode = "Lab results"

    with tab_scan:
        st.markdown("Snapshots of CT, X-ray, or MRI images, or a short video clip "
                    "(like an ear-scope recording). A video gets turned into up "
                    f"to {MAX_VIDEO_FRAMES} timestamped still frames "
                    f"({MAX_TOTAL_IMAGES} images max per read) — the app sees "
                    "the frames, not the motion between them. Honest warning: "
                    "one photo of one slice is a tiny fraction of a real study "
                    "— the app will tell you plainly when that's all it can "
                    "say. If you have the radiologist's written report, upload "
                    "that too: the report wins.")
        scan_files = st.file_uploader("Upload scan snapshots or videos",
                                      key="scan_files",
                                      type=["png", "jpg", "jpeg", "pdf",
                                            "mp4", "mov", "webm", "mkv"],
                                      accept_multiple_files=True)
        scan_ctx = st.text_input("Anything you want it to pay attention to? (optional)",
                                 key="scan_ctx",
                                 placeholder="e.g. pain is on my lower right side")
        # whichever tab's button gets pressed decides the mode — track via which
        # uploader actually has files, defaulting to the lab tab
        if scan_files:
            files, context, mode = scan_files, scan_ctx, "Scan snapshot"

    st.divider()
    st.caption("🔒 Privacy: uploads are sent to OpenRouter's API for analysis, "
               "and free models may log or train on what you send. For a "
               "video, only the extracted still frames are sent — not the "
               "whole video or its sound. "
               "Crop out your name and date of birth before uploading if you can.")

    if st.button("Read it straight", type="primary", use_container_width=True):
        images = pil_images_from_uploads(files) if files else []
        if not api_key:
            st.error("Add your OpenRouter API key in the sidebar first — the app can't think without one. (Free key: openrouter.ai/keys)")
        elif not images and not pasted_text.strip():
            st.warning("Upload a photo, PDF, or video — or paste the results "
                       "text first.")
        else:
            parts = [{"type": "text", "text":
                      f"MODE: {mode}\n\n"
                      f"User's note: {context.strip() or '(none)'}\n\n"
                      "Give me the straight read."}]
            if any(label for _, label in images):
                parts.append({"type": "text", "text":
                              "Video uploads are shown as timestamped still "
                              "frames in order. The motion between frames, "
                              "and any sound, are not visible — say so "
                              "where that limits the read."})
            if pasted_text.strip():
                parts.append({"type": "text",
                              "text": "RESULTS TEXT (pasted by user):\n" + pasted_text.strip()})
            for img, label in images:
                if label:
                    parts.append({"type": "text", "text": label})
                parts.append(image_part(img, is_video_frame=bool(label)))

            st.session_state.messages = [{"role": "user", "content": parts}]
            st.session_state.attachments = [img for img, _ in images]
            st.session_state.attachment_labels = [label or "upload"
                                                  for _, label in images]
            try:
                with st.spinner("Looking closely…"):
                    client = OpenAI(api_key=api_key, base_url=BASE_URL,
                                    max_retries=0)
                    (answer, model_used,
                     used_reduced) = ask(client, model,
                                         st.session_state.messages)
                    st.session_state.model_used = model_used
                    st.session_state.used_reduced = used_reduced
                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.session_state.meta = {
                    "time": datetime.now().strftime("%b %d, %I:%M %p"),
                    "mode": mode,
                    "context": context.strip(),
                    "response": answer,
                    "model": model_used,
                }
                save_session(st.session_state.meta)
                st.session_state.active = True
                st.rerun()
            except Exception as e:
                friendly_error(e, "tap “Read it straight” again")

# ---------------------------------------------------------------------------
# Conversation view — the read plus follow-up questions
# ---------------------------------------------------------------------------
else:
    if st.button("↩ Start over"):
        for key, default in [("active", False), ("messages", []), ("meta", {}),
                             ("attachments", []), ("attachment_labels", []),
                             ("model_used", ""), ("used_reduced", False)]:
            st.session_state[key] = default
        st.rerun()

    st.caption(f"Mode: **{st.session_state.meta.get('mode', '')}** · "
               f"Brain: **{st.session_state.model_used or model_label}**")
    if st.session_state.used_reduced:
        st.warning("The free providers kept failing on the full set, so "
                   "this read used only the first 4 images.")

    for i, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                # show the text bits and thumbnails, not the raw base64
                for part in m["content"]:
                    if part["type"] == "text":
                        st.markdown(part["text"])
                if i == 0 and st.session_state.attachments:
                    captions = st.session_state.attachment_labels
                    if len(captions) != len(st.session_state.attachments):
                        captions = ["upload"] * len(st.session_state.attachments)
                    st.image(st.session_state.attachments, width=220,
                             caption=captions)
            else:
                st.markdown(m["content"])

    followup = st.chat_input("Ask a follow-up — what does that value mean, what should I ask my doctor…")
    if followup:
        st.session_state.messages.append(
            {"role": "user", "content": [{"type": "text", "text": followup}]})
        try:
            with st.spinner("Thinking…"):
                client = OpenAI(api_key=api_key, base_url=BASE_URL,
                                max_retries=0)
                (answer, model_used,
                 used_reduced) = ask(client, model,
                                     st.session_state.messages)
                st.session_state.model_used = model_used
                st.session_state.used_reduced = (st.session_state.used_reduced
                                                 or used_reduced)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            history = load_history()
            if history:
                history[0]["response"] += f"\n\n**You:** {followup}\n\n{answer}"
                write_history(history)
            st.rerun()
        except Exception as e:
            friendly_error(e, "ask again")
            st.session_state.messages.pop()  # drop the failed question so retry is clean
