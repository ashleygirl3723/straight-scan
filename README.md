# Straight Scan 🩻

An AI health reader that says what it actually sees. Upload a photo of lab/test
results, a snapshot of a CT scan (X-ray and MRI too), or a short video, and it
gives you a straight, honest read: what's visible, how sure it is, what it
**can't** tell from a photo, a plain-English summary, and questions to ask
your doctor.

Videos (mp4, mov, webm, mkv — e.g. a phone ear-scope clip) are turned into
up to 8 evenly spaced, timestamped still frames, so the AI reads the sequence
in order. It sees the frames, not the motion between them or any sound.
Photos, PDF pages, and video frames together are capped at 12 images per read.
Frame extraction uses `imageio` + `imageio-ffmpeg` (in `requirements.txt`),
which bundles its own ffmpeg, so nothing extra needs installing.

Its core rule: **describe, never diagnose.** It tags every observation CLEAR /
UNCERTAIN / CAN'T TELL, admits when a photo is too poor to read, and never
contradicts a radiologist's written report. If the honest answer is "not much,"
it says that.

## What it won't do

- It won't diagnose you or tell you what's wrong with your health.
- It won't overrule your doctor or radiologist — ever.
- It won't pretend a single phone photo of one CT slice is a full study.

## Run it on your computer

```bash
cd straight-scan
pip install -r requirements.txt
streamlit run app.py
```

It opens in your browser. Paste your OpenRouter API key in the sidebar
(it's only kept for that session).

## Put it on the internet free (so it works from your phone)

1. Put these files in a GitHub repo (github.com → New repository → upload files).
2. Go to share.streamlit.io → "New app" → pick your repo → Deploy.
3. In the deployed app: ⋮ menu → Settings → Secrets, and add:
   `OPENROUTER_API_KEY = "sk-or-your-key-here"`
4. Open the app's URL on your phone and bookmark it. Done — no key needed afterward.

## Where to get an API key

openrouter.ai/keys → sign up → Create key. It's free — no card, no paid
credit. The default brain is `openrouter/free`, an auto-router that picks a
free vision model with room. The same key powers Coin Checker and your other
apps, if you run them. Free providers sometimes return "busy/down" errors
(429/503) — the app automatically retries other free vision models, and as a
last resort resends with only the first 4 images, before asking you to wait
a minute and try again.

## Privacy note

Uploads are sent to OpenRouter's API for analysis — that's how the app thinks.
For a video, only the extracted still frames are sent, not the whole video or
its sound. Free models may log or train on what you send — the app explicitly
allows data-collecting free endpoints, because many free vision providers
won't serve the request otherwise — so crop your name
and date of birth out of photos before uploading when you can.
Saved reads live in `history.json` in the app folder; hit "Clear saved reads"
in the sidebar to wipe them.

## Use the brain anywhere (no app needed)

`straight-scan-prompt.md` is the system prompt by itself. Paste it at the top
of any AI chat that can see images (ChatGPT, Claude, whatever), attach your
photo, and that chat becomes Straight Scan.

## Make it yours

- `DEFAULT_MODEL` at the top of `app.py`, or the Model box in the sidebar —
  any vision-capable OpenRouter model works; free ones end in `:free`, and
  `openrouter/free` auto-picks one with room.
- `MAX_PDF_PAGES` — how many pages of a PDF get sent (default 6).
- `MAX_VIDEO_FRAMES` — still frames pulled from each video (default 8);
  `MAX_TOTAL_IMAGES` caps photos + PDF pages + frames per read (default 12).
- `SYSTEM_PROMPT` — the honesty rules. Tweak a rule, re-run, see how the
  answers change.
