#!/usr/bin/env python3
"""Daily bilingual Shorts/Reels generator -> ./out (mp4 + YT/IG metadata)."""
import asyncio, datetime as dt, glob, json, logging, os, random, re, sys, tempfile, time
from pathlib import Path

import edge_tts
import numpy as np
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont, features
from moviepy import AudioFileClip, ImageClip, concatenate_videoclips

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("agent")

# ---------- config ----------
LANG = os.getenv("LANGUAGE", "en").strip().lower()
if LANG not in ("en", "hi"):
    sys.exit("LANGUAGE must be 'en' or 'hi'")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
VOICE = os.getenv("VOICE_EN", "en-IN-NeerjaNeural") if LANG == "en" else os.getenv("VOICE_HI", "hi-IN-SwaraNeural")
RATE = os.getenv("TTS_RATE", "+0%")
OUT = Path(os.getenv("OUT_DIR", "out"))
TRIES = 4
W, H = 1080, 1920
# Safe zone clear of Shorts/Reels UI: top bar, right action rail, bottom caption/CTA area
SAFE = dict(left=70, right=130, top=260, bottom=420)
X0, Y0, X1, Y1 = SAFE["left"], SAFE["top"], W - SAFE["right"], H - SAFE["bottom"]

NICHES = [
    "backpacks & laptop bags for college/office",
    "cabin luggage & trolley bags for train/flight trips",
    "study table & desk organisers for students",
    "desk lamps & study utility items",
    "kitchen storage & home organisation",
    "skincare basics for Indian weather (no medical claims)",
    "hair care & grooming basics (no medical claims)",
    "books: productivity & personal-finance reading lists",
    "stationery & note-taking setups for exam prep",
    "travel accessories (packing cubes, organisers, pouches)",
    "water bottles & lunch boxes for daily commute",
    "small-space home utility (hooks, racks, foldables)",
]
ANGLES = [
    "3 mistakes to avoid when buying",
    "checklist to use before you buy",
    "what actually matters vs marketing hype",
    "who should buy this and who should skip it",
    "one small daily habit that makes this category easier",
    "common myths people believe",
]
DISCLOSURE = {
    "en": "Affiliate links: I may earn a commission at no extra cost to you.",
    "hi": "एफिलिएट लिंक: खरीदने पर मुझे कमीशन मिल सकता है, आपको कोई अतिरिक्त खर्च नहीं।",
}[LANG]
PALETTES = [
    ((18, 24, 38), (52, 73, 120), (255, 214, 10)),
    ((30, 20, 45), (110, 60, 140), (255, 170, 60)),
    ((8, 40, 38), (20, 110, 100), (255, 235, 120)),
    ((40, 20, 20), (150, 60, 60), (255, 230, 170)),
]

# ---------- fonts ----------
FONT_GLOBS = {
    "hi": ["/usr/share/fonts/**/NotoSansDevanagari-Bold.ttf", "/usr/share/fonts/**/NotoSansDevanagari-Regular.ttf",
           "/usr/share/fonts/**/NotoSerifDevanagari-Bold.ttf", "C:/Windows/Fonts/Nirmala*.ttf"],
    "en": ["/usr/share/fonts/**/NotoSans-Bold.ttf", "/usr/share/fonts/**/DejaVuSans-Bold.ttf",
           "C:/Windows/Fonts/arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"],
}

def find_font() -> str:
    env = os.getenv("FONT_PATH")
    if env and Path(env).exists():
        return env
    for pat in FONT_GLOBS[LANG]:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError("No suitable font found; install fonts-noto-core or set FONT_PATH")

FONT_FILE = find_font()
RAQM = features.check("raqm")
if LANG == "hi" and not RAQM:
    sys.exit("Pillow lacks libraqm: Devanagari would render broken. apt install libraqm0 libfribidi0")
LAYOUT = ImageFont.Layout.RAQM if RAQM else ImageFont.Layout.BASIC

def load_font(size: int):
    return ImageFont.truetype(FONT_FILE, size, layout_engine=LAYOUT)

# ---------- prompt + strict validation ----------
BAN = re.compile(r"guarantee|100\s*%|miracle|\bcures?\b|best price|₹|\bRs\.?\s?\d|rupee|गारंटी|चमत्कार|रुपय|इलाज", re.I)
LATIN = re.compile(r"[A-Za-z]")
TAG = re.compile(r"^#[\w\u0900-\u097F]+$")

def build_prompt(niche: str, angle: str, feedback: str) -> str:
    if LANG == "hi":
        lang_rule = ("Write ALL text fields (narration, on_screen, yt_title, yt_pinned_comment, ig_caption) in simple, "
                     "conversational Hindi in Devanagari script ONLY. No Latin letters at all; transliterate English words "
                     "(e.g. लैपटॉप, बैकपैक). Hashtags may be Latin or Devanagari.")
    else:
        lang_rule = "Write in simple, friendly Indian English."
    return f"""You write short-form video scripts (YouTube Shorts / Instagram Reels, 9:16, ~35-50 seconds) for Indian viewers.
Niche: {niche}
Angle: {angle}
{lang_rule}
Rules:
- Generic buying-guide advice only. No specific brand/model names, NO prices or currency symbols, no discounts, no ratings.
- No fake personal testimonials ("I used this for 6 months"), no medical/skin/hair treatment claims, no guarantees, no "best"/"#1" claims.
- Scene 1 is a hook (on_screen max 8 words). Last scene is a CTA pointing to the pinned comment / link in bio.
- 5 to 7 scenes. narration: 6-28 words per scene, total max 150 words. on_screen: max 12 words, punchy.
- yt_title max 85 chars. yt_pinned_comment max 350 chars (include a CTA, no URLs). ig_caption max 700 chars (no URLs).
- hashtags: 8-12 items. affiliate_search_terms: 2-4 plain phrases a human can search on the store to pick a real product.
Return ONLY a JSON object with exactly these keys:
{{"topic": str, "scenes": [{{"narration": str, "on_screen": str}}], "yt_title": str, "yt_pinned_comment": str,
 "ig_caption": str, "hashtags": [str], "affiliate_search_terms": [str]}}
{feedback}"""

def _str(d: dict, k: str, lo: int, hi: int) -> str:
    v = d.get(k)
    if not isinstance(v, str):
        raise ValueError(f"'{k}' must be a string")
    v = " ".join(v.split())
    if not lo <= len(v) <= hi:
        raise ValueError(f"'{k}' length {len(v)} outside {lo}-{hi}")
    if BAN.search(v):
        raise ValueError(f"'{k}' contains banned claim/price wording")
    if LANG == "hi" and LATIN.search(v):
        raise ValueError(f"'{k}' must be Devanagari only (found Latin letters)")
    return v

def validate(d) -> dict:
    if not isinstance(d, dict):
        raise ValueError("root must be an object")
    out = {"topic": _str(d, "topic", 3, 120)}
    scenes = d.get("scenes")
    if not isinstance(scenes, list) or not 5 <= len(scenes) <= 7:
        raise ValueError("'scenes' must be a list of 5-7 items")
    clean, total = [], 0
    for i, s in enumerate(scenes):
        if not isinstance(s, dict):
            raise ValueError(f"scene {i} must be an object")
        n = _str(s, "narration", 15, 300)
        o = _str(s, "on_screen", 2, 90)
        nw = len(n.split())
        if not 6 <= nw <= 30 or len(o.split()) > 12:
            raise ValueError(f"scene {i} word counts out of range")
        total += nw
        clean.append({"narration": n, "on_screen": o})
    if total > 150:
        raise ValueError(f"total narration {total} words > 150")
    out["scenes"] = clean
    out["yt_title"] = _str(d, "yt_title", 8, 85)
    out["yt_pinned_comment"] = _str(d, "yt_pinned_comment", 20, 350)
    out["ig_caption"] = _str(d, "ig_caption", 20, 700)
    tags = d.get("hashtags")
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError("'hashtags' must be list of strings")
    norm = []
    for t in tags:
        t = "#" + t.strip().lstrip("#").replace(" ", "")
        if not TAG.match(t):
            raise ValueError(f"bad hashtag {t!r}")
        if t.lower() not in [x.lower() for x in norm]:
            norm.append(t)
    if not 6 <= len(norm) <= 15:
        raise ValueError("need 6-15 unique hashtags")
    if "#ad" not in [x.lower() for x in norm]:
        norm.append("#ad")
    out["hashtags"] = norm
    terms = d.get("affiliate_search_terms")
    if not isinstance(terms, list) or not 2 <= len(terms) <= 4 or not all(isinstance(t, str) and 2 < len(t) < 80 for t in terms):
        raise ValueError("'affiliate_search_terms' must be 2-4 short strings")
    out["affiliate_search_terms"] = [t.strip() for t in terms]
    return out

def generate(client, niche: str, angle: str) -> dict:
    feedback, last = "", None
    for i in range(1, TRIES + 1):
        try:
            r = client.models.generate_content(
                model=MODEL,
                contents=build_prompt(niche, angle, feedback),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", temperature=0.9, max_output_tokens=4096,
                    thinking_config=types.ThinkingConfig(thinking_budget=0)),
            )
            txt = (r.text or "").strip()
            txt = re.sub(r"^```(?:json)?|```$", "", txt).strip()
            return validate(json.loads(txt))
        except Exception as e:  # network, quota, JSON, validation
            last = e
            log.warning("Gemini attempt %d/%d failed: %s", i, TRIES, e)
            feedback = f"\nYour previous output was rejected: {e}. Fix this and follow ALL rules."
            time.sleep(min(60, 6 * 2 ** (i - 1)) + random.random())
    raise RuntimeError(f"Gemini generation failed: {last}")

# ---------- TTS ----------
async def _tts(text: str, path: Path):
    await edge_tts.Communicate(text, VOICE, rate=RATE).save(str(path))

def tts(text: str, path: Path):
    last = None
    for i in range(1, TRIES + 1):
        try:
            asyncio.run(_tts(text, path))
            if path.exists() and path.stat().st_size > 1000:
                return
            raise RuntimeError("empty audio file")
        except Exception as e:
            last = e
            log.warning("TTS attempt %d/%d failed: %s", i, TRIES, e)
            time.sleep(3 * i)
    raise RuntimeError(f"TTS failed: {last}")

# ---------- frames ----------
def gradient(c1, c2) -> Image.Image:
    t = np.linspace(0, 1, H)[:, None, None]
    arr = np.array(c1) * (1 - t) + np.array(c2) * t
    return Image.fromarray(np.repeat(arr, W, axis=1).astype("uint8"), "RGB")

def wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])

def fit(draw, text, max_w, max_h, start=100, minimum=44):
    size = start
    while True:
        lines = wrap(draw, text, load_font(size), max_w)
        lh = int(size * 1.4)
        if len(lines) * lh <= max_h or size <= minimum:
            return size, lines, lh
        size -= 4

def render_frame(text: str, idx: int, total: int) -> Image.Image:
    pal = PALETTES[dt.date.today().toordinal() % len(PALETTES)]
    img = gradient(pal[0], pal[1]).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle((X0, Y0, X1, Y1), 48, fill=(0, 0, 0, 120))
    od.rounded_rectangle((X0, Y0 - 36, X1, Y0 - 24), 6, fill=(255, 255, 255, 60))
    od.rounded_rectangle((X0, Y0 - 36, X0 + int((X1 - X0) * (idx + 1) / total), Y0 - 24), 6, fill=pal[2] + (255,))
    img = Image.alpha_composite(img, ov)
    d = ImageDraw.Draw(img)

    pad, max_w = 50, (X1 - X0) - 100
    foot_font = load_font(34)
    foot_lines = wrap(d, DISCLOSURE, foot_font, max_w)
    foot_h = len(foot_lines) * 48
    box_h = (Y1 - Y0) - 2 * pad - foot_h - 20
    size, lines, lh = fit(d, text, max_w, box_h)
    font = load_font(size)
    y = Y0 + pad + (box_h - lh * len(lines)) / 2
    fill = pal[2] if idx == 0 else (255, 255, 255)
    for ln in lines:
        w = d.textlength(ln, font=font)
        d.text((X0 + ((X1 - X0) - w) / 2, y), ln, font=font, fill=fill, stroke_width=2, stroke_fill=(0, 0, 0))
        y += lh
    fy = Y1 - pad - foot_h
    for ln in foot_lines:
        w = d.textlength(ln, font=foot_font)
        d.text((X0 + ((X1 - X0) - w) / 2, fy), ln, font=foot_font, fill=(230, 230, 230))
        fy += 48
    return img.convert("RGB")

# ---------- video ----------
def build_video(data: dict, tmp: Path, out_path: Path):
    scenes, clips = data["scenes"], []
    try:
        for i, s in enumerate(scenes):
            ap = tmp / f"s{i}.mp3"
            tts(s["narration"], ap)
            audio = AudioFileClip(str(ap))
            frame = np.array(render_frame(s["on_screen"], i, len(scenes)))
            clips.append(ImageClip(frame).with_duration(audio.duration + 0.35).with_audio(audio))
        total = sum(c.duration for c in clips)
        log.info("Total duration %.1fs", total)
        if total > 180:
            raise RuntimeError("video longer than 180s")
        if total > 60:
            log.warning("Over 60s: fine for Shorts (<=3min) but consider trimming for Reels engagement")
        final = concatenate_videoclips(clips, method="compose")
        final.write_videofile(
            str(out_path), fps=30, codec="libx264", audio_codec="aac", preset="medium", threads=2, logger=None,
            temp_audiofile=str(tmp / "mix.m4a"),
            ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart"])
        final.close()
    finally:
        for c in clips:
            try:
                c.close()
            except Exception:
                pass

# ---------- metadata ----------
def write_meta(data: dict, stem: str):
    title = data["yt_title"] if "#shorts" in data["yt_title"].lower() else f"{data['yt_title']} #Shorts"
    tags = " ".join(data["hashtags"])
    yt = (f"TITLE:\n{title}\n\nPINNED COMMENT (post manually, add your affiliate link):\n{data['yt_pinned_comment']}\n\n"
          f"DESCRIPTION:\n{data['yt_pinned_comment']}\n\n{DISCLOSURE}\n\n{tags}\n\n"
          f"STORE SEARCH TERMS (pick a REAL product you've verified):\n- " + "\n- ".join(data["affiliate_search_terms"]) + "\n")
    ig = f"CAPTION:\n{DISCLOSURE}\n\n{data['ig_caption']}\n\nHASHTAGS:\n{tags}\n"
    (OUT / f"{stem}_youtube.txt").write_text(yt, encoding="utf-8")
    (OUT / f"{stem}_instagram.txt").write_text(ig, encoding="utf-8")
    (OUT / f"{stem}_raw.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------- main ----------
def main():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY missing")
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    today = dt.datetime.now(ist).date()
    rng = random.Random(today.toordinal())
    niche = os.getenv("NICHE") or NICHES[today.toordinal() % len(NICHES)]
    angle = rng.choice(ANGLES)
    log.info("Lang=%s voice=%s niche=%s angle=%s font=%s", LANG, VOICE, niche, angle, FONT_FILE)

    data = generate(genai.Client(api_key=key), niche, angle)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"{today.isoformat()}_{LANG}"
    mp4 = OUT / f"{stem}.mp4"
    try:
        with tempfile.TemporaryDirectory(prefix="agent_") as t:  # auto-cleans temp mp3/m4a
            build_video(data, Path(t), mp4)
        write_meta(data, stem)
    except Exception:
        mp4.unlink(missing_ok=True)
        raise
    log.info("Done: %s", mp4)

if __name__ == "__main__":
    main()
