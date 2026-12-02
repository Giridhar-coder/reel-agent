#!/usr/bin/env python3
"""Daily high-retention Aptitude & AI Explainer Reels/Shorts generator -> ./out"""
import asyncio
import datetime as dt
import glob
import io
import json
import logging
import os
import random
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

import edge_tts
import numpy as np
from google import genai
from google.genai import types
from moviepy import AudioFileClip, CompositeVideoClip, ImageClip, VideoFileClip, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFont, features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("agent")

# ---------- Config ----------
LANG = os.getenv("LANGUAGE", "en").strip().lower()
if LANG not in ("en", "hi"):
    sys.exit("LANGUAGE must be 'en' or 'hi'")

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
VOICE = os.getenv("VOICE_EN", "en-IN-PrabhatNeural") if LANG == "en" else os.getenv("VOICE_HI", "hi-IN-MadhurNeural")
RATE = os.getenv("TTS_RATE", "+8%")  # Slightly faster pacing for higher Reels retention
OUT = Path(os.getenv("OUT_DIR", "out"))
PEXELS_KEY = os.getenv("PEXELS_API_KEY", "").strip()
TRIES = 4
W, H = 1080, 1920

# Safe zone clear of Shorts/Reels UI buttons & bottom captions
SAFE = dict(left=70, right=140, top=240, bottom=420)
X0, Y0, X1, Y1 = SAFE["left"], SAFE["top"], W - SAFE["right"], H - SAFE["bottom"]

TOPICS = [
    {
        "category": "APTITUDE SHORTCUT",
        "topic": "Trains crossing each other (Relative Speed trick for placements)",
        "pexels_query": "train railway fast motion",
        "style": "aptitude",
    },
    {
        "category": "AI WORKFLOW",
        "topic": "How to use Claude to debug and refactor code 10x faster",
        "pexels_query": "coding laptop dark screen",
        "style": "ai_tech",
    },
    {
        "category": "APTITUDE SHORTCUT",
        "topic": "Time and Work LCM shortcut without using fractions",
        "pexels_query": "clock time study desk",
        "style": "aptitude",
    },
    {
        "category": "INTERVIEW PREP",
        "topic": "Two-Pointer technique explained visually for coding interviews",
        "pexels_query": "technology abstract data dark",
        "style": "ai_tech",
    },
    {
        "category": "APTITUDE SHORTCUT",
        "topic": "Percentage to Fraction conversion trick for instant calculation",
        "pexels_query": "mathematics notebook writing",
        "style": "aptitude",
    },
    {
        "category": "AI PRODUCTIVITY",
        "topic": "System prompt structure that stops AI from giving generic answers",
        "pexels_query": "futuristic technology minimal dark",
        "style": "ai_tech",
    },
]

# ---------- Fonts ----------
FONT_GLOBS = {
    "hi": [
        "/usr/share/fonts/**/NotoSansDevanagari-Bold.ttf",
        "/usr/share/fonts/**/NotoSansDevanagari-Regular.ttf",
        "C:/Windows/Fonts/Nirmala*.ttf",
    ],
    "en": [
        "/usr/share/fonts/**/NotoSans-Bold.ttf",
        "/usr/share/fonts/**/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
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
    sys.exit("Pillow lacks libraqm: install libraqm0 libfribidi0")
LAYOUT = ImageFont.Layout.RAQM if RAQM else ImageFont.Layout.BASIC


def load_font(size: int):
    return ImageFont.truetype(FONT_FILE, size, layout_engine=LAYOUT)


# ---------- Prompt & Validation ----------
LATIN = re.compile(r"[A-Za-z]")
TAG = re.compile(r"^#[\w\u0900-\u097F]+$")


def build_prompt(item: dict, feedback: str) -> str:
    if LANG == "hi":
        lang_rule = (
            "Write ALL narration and board_line fields in crisp, conversational Hindi in Devanagari script ONLY. "
            "Transliterate English tech/math words into Devanagari (e.g., स्पीड, ट्रेन, क्लॉड, कोड, शॉर्टकट). "
            "Do NOT use Latin characters in narration or board_line. Hashtags can be English or Hindi."
        )
    else:
        lang_rule = "Write in crisp, energetic Indian English suitable for engineering students and young professionals."

    return f"""You create viral, high-retention 35-45 second educational Reels / YouTube Shorts.
Category: {item['category']}
Topic: {item['topic']}
{lang_rule}

Structure rules (CRITICAL):
- Create 5 scenes that build a visual step-by-step board on screen:
  * Scene 1: Scroll-stopping hook or concrete exam/coding problem statement.
  * Scene 2: Why normal methods are slow + the core shortcut/concept.
  * Scene 3: Step 1 of solving the exact example with real numbers or concrete prompt/code pattern.
  * Scene 4: Step 2 / final calculation or key takeaway.
  * Scene 5: Quick practice challenge for the viewer + save/follow CTA.
- Each scene has:
  * "narration": 10-24 spoken words (fast, clear, engaging, total across all 5 scenes <= 115 words).
  * "board_line": A short, high-impact visual line (max 9 words) that stays on the step-by-step board (e.g., "Train A = 60 km/h | Train B = 90 km/h" or "Step 1: Add speeds = 150 km/h").
  * "highlight_word": 2-4 punchy words shown in bright accent color at the top of that scene.
- Do NOT include any affiliate links, product ads, or disclaimers.
- Return ONLY valid JSON with exact keys:
{{
  "hook_title": str,
  "scenes": [
    {{"narration": str, "board_line": str, "highlight_word": str}}
  ],
  "yt_title": str,
  "yt_description": str,
  "ig_caption": str,
  "hashtags": [str]
}}
{feedback}"""


def _clean_str(d: dict, k: str, lo: int, hi: int, check_hindi: bool = True) -> str:
    v = d.get(k)
    if not isinstance(v, str):
        raise ValueError(f"'{k}' must be a string")
    v = " ".join(v.split())
    if not lo <= len(v) <= hi:
        raise ValueError(f"'{k}' length {len(v)} outside {lo}-{hi}")
    if check_hindi and LANG == "hi" and LATIN.search(v):
        raise ValueError(f"'{k}' must use Devanagari only (found Latin letters)")
    return v


def validate(d: dict) -> dict:
    if not isinstance(d, dict):
        raise ValueError("Root must be a JSON object")
    out = {
        "hook_title": _clean_str(d, "hook_title", 4, 70),
        "yt_title": _clean_str(d, "yt_title", 8, 90, check_hindi=False),
        "yt_description": _clean_str(d, "yt_description", 20, 500, check_hindi=False),
        "ig_caption": _clean_str(d, "ig_caption", 20, 600, check_hindi=False),
    }
    scenes = d.get("scenes")
    if not isinstance(scenes, list) or not 4 <= len(scenes) <= 6:
        raise ValueError("'scenes' must have 4-6 items")

    clean_scenes = []
    total_words = 0
    for i, s in enumerate(scenes):
        if not isinstance(s, dict):
            raise ValueError(f"Scene {i} must be an object")
        narr = _clean_str(s, "narration", 15, 240)
        board = _clean_str(s, "board_line", 3, 75)
        hi_word = _clean_str(s, "highlight_word", 2, 40)
        nw = len(narr.split())
        if nw > 28 or len(board.split()) > 12:
            raise ValueError(f"Scene {i} word count too high")
        total_words += nw
        clean_scenes.append({"narration": narr, "board_line": board, "highlight_word": hi_word})

    if total_words > 130:
        raise ValueError(f"Total narration {total_words} words > 130")
    out["scenes"] = clean_scenes

    tags = d.get("hashtags", [])
    norm = []
    for t in tags:
        if isinstance(t, str):
            t = "#" + t.strip().lstrip("#").replace(" ", "")
            if TAG.match(t) and t.lower() not in [x.lower() for x in norm]:
                norm.append(t)
    if len(norm) < 5:
        norm.extend(["#Aptitude", "#Coding", "#PlacementPrep", "#TechShorts", "#StudyTips"])
    out["hashtags"] = norm[:12]
    return out


def generate_script(client, item: dict) -> dict:
    feedback, last = "", None
    for attempt in range(1, TRIES + 1):
        try:
            r = client.models.generate_content(
                model=MODEL,
                contents=build_prompt(item, feedback),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.8,
                    max_output_tokens=4096,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            txt = re.sub(r"^```(?:json)?|```$", "", (r.text or "").strip()).strip()
            return validate(json.loads(txt))
        except Exception as e:
            last = e
            log.warning("Gemini attempt %d/%d failed: %s", attempt, TRIES, e)
            feedback = f"\nPrevious output failed validation: {e}. Fix it strictly."
            time.sleep(3 * attempt)
    raise RuntimeError(f"Gemini generation failed: {last}")


# ---------- Pexels Background Video ----------
def fetch_pexels_video(query: str, dest: Path) -> bool:
    """Downloads a vertical HD stock video from Pexels if PEXELS_API_KEY is configured."""
    if not PEXELS_KEY:
        return False
    try:
        q = urllib.parse.quote(query)
        url = f"https://api.pexels.com/videos/search?query={q}&orientation=portrait&size=medium&per_page=8"
        req = urllib.request.Request(url, headers={"Authorization": PEXELS_KEY, "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        videos = payload.get("videos", [])
        if not videos:
            return False
        chosen = random.choice(videos)
        files = chosen.get("video_files", [])
        # Prefer portrait mp4 around 720p-1080p
        mp4s = [f for f in files if f.get("file_type") == "video/mp4" and f.get("height", 0) >= 960]
        if not mp4s:
            mp4s = [f for f in files if f.get("file_type") == "video/mp4"]
        if not mp4s:
            return False

        mp4s.sort(key=lambda x: abs(x.get("width", 1080) - 1080))
        dl_url = mp4s[0]["link"]
        dl_req = urllib.request.Request(dl_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(dl_req, timeout=45) as vresp:
            dest.write_bytes(vresp.read())
        return dest.exists() and dest.stat().st_size > 50_000
    except Exception as e:
        log.warning("Pexels fetch skipped (%s); using animated dark board background.", e)
        return False


# ---------- TTS ----------
async def _tts(text: str, path: Path):
    await edge_tts.Communicate(text, VOICE, rate=RATE).save(str(path))


def tts(text: str, path: Path):
    for i in range(1, TRIES + 1):
        try:
            asyncio.run(_tts(text, path))
            if path.exists() and path.stat().st_size > 1000:
                return
        except Exception as e:
            log.warning("TTS attempt %d/%d failed: %s", i, TRIES, e)
            time.sleep(2 * i)
    raise RuntimeError("TTS failed after retries")


# ---------- Visual Board Overlay (Transparent RGBA) ----------
def wrap_text(draw, text: str, font, max_w: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        candidate = f"{cur} {word}".strip()
        if draw.textlength(candidate, font=font) <= max_w:
            cur = candidate
        else:
            if cur:
                lines.append(cur)
            cur = word
    return lines + ([cur] if cur else [])


def render_overlay_card(category: str, scenes: list[dict], active_idx: int, has_bg_video: bool) -> np.ndarray:
    """
    Renders a progressive step-by-step problem-solving board:
    - Shows completed steps above in clean white/gray
    - Highlights the active step in bright cyan/amber
    - Leaves semi-transparent dark backdrop so Pexels video shows through clearly
    """
    alpha_bg = 165 if has_bg_video else 255
    img = Image.new("RGBA", (W, H), (10, 14, 24, alpha_bg))
    draw = ImageDraw.Draw(img)

    # Subtle tech grid lines for visual texture
    grid_color = (255, 255, 255, 14)
    for gx in range(0, W, 90):
        draw.line([(gx, 0), (gx, H)], fill=grid_color, width=1)
    for gy in range(0, H, 90):
        draw.line([(0, gy), (W, gy)], fill=grid_color, width=1)

    # Main frosted board container inside safe zone
    draw.rounded_rectangle((X0, Y0, X1, Y1), radius=36, fill=(17, 24, 39, 215), outline=(56, 189, 248, 140), width=3)

    # Top progress bar
    total = len(scenes)
    bar_x0, bar_x1, bar_y = X0 + 36, X1 - 36, Y0 + 32
    draw.rounded_rectangle((bar_x0, bar_y, bar_x1, bar_y + 10), radius=5, fill=(51, 65, 85, 255))
    prog_w = int((bar_x1 - bar_x0) * ((active_idx + 1) / total))
    draw.rounded_rectangle((bar_x0, bar_y, bar_x0 + prog_w, bar_y + 10), radius=5, fill=(56, 189, 248, 255))

    # Category pill badge
    cat_font = load_font(30)
    draw.text((bar_x0, bar_y + 26), f"● {category}", font=cat_font, fill=(56, 189, 248, 255))

    # Active scene big punchy highlight banner
    hi_font = load_font(48)
    hi_text = scenes[active_idx]["highlight_word"]
    hi_lines = wrap_text(draw, hi_text, hi_font, (X1 - X0) - 72)
    cur_y = bar_y + 80
    for hl in hi_lines:
        draw.text((bar_x0, cur_y), hl, font=hi_font, fill=(250, 204, 21, 255))
        cur_y += 60

    cur_y += 20
    draw.line([(bar_x0, cur_y), (bar_x1, cur_y)], fill=(71, 85, 105, 180), width=2)
    cur_y += 28

    # Progressive step-by-step board (shows steps 0..active_idx)
    step_font = load_font(38)
    max_text_w = (X1 - X0) - 110

    for idx in range(active_idx + 1):
        is_current = idx == active_idx
        step_text = scenes[idx]["board_line"]
        wrapped = wrap_text(draw, step_text, step_font, max_text_w)
        block_h = len(wrapped) * 50 + 28

        if cur_y + block_h > Y1 - 30:
            break

        box_fill = (30, 41, 59, 245) if is_current else (15, 23, 42, 180)
        border_col = (250, 204, 21, 255) if is_current else (51, 65, 85, 160)
        text_col = (255, 255, 255, 255) if is_current else (148, 163, 184, 255)

        draw.rounded_rectangle(
            (bar_x0, cur_y, bar_x1, cur_y + block_h),
            radius=18,
            fill=box_fill,
            outline=border_col,
            width=3 if is_current else 1,
        )

        ty = cur_y + 14
        for wl in wrapped:
            draw.text((bar_x0 + 22, ty), wl, font=step_font, fill=text_col)
            ty += 50

        cur_y += block_h + 18

    return np.array(img)


# ---------- Video Assembly with Zoom Motion & Pexels B-Roll ----------
def build_video(item: dict, data: dict, tmp: Path, out_path: Path):
    scenes = data["scenes"]
    pexels_mp4 = tmp / "bg_pexels.mp4"
    has_bg_video = fetch_pexels_video(item["pexels_query"], pexels_mp4)

    scene_clips = []
    bg_source = None

    try:
        for i, s in enumerate(scenes):
            ap = tmp / f"s{i}.mp3"
            tts(s["narration"], ap)
            audio = AudioFileClip(str(ap))
            dur = audio.duration + 0.25

            overlay_rgba = render_overlay_card(item["category"], scenes, i, has_bg_video)
            # Smooth Ken Burns zoom-in effect (1.00 -> 1.07) so the board feels alive
            card_clip = (
                ImageClip(overlay_rgba)
                .with_duration(dur)
                .resized(lambda t, d=dur: 1.0 + 0.06 * (t / max(d, 0.1)))
                .with_position("center")
            )
            scene_clips.append(card_clip.with_audio(audio))

        foreground = concatenate_videoclips(scene_clips, method="compose")
        total_dur = foreground.duration

        if has_bg_video:
            bg_source = VideoFileClip(str(pexels_mp4)).without_audio()
            # Resize & center-crop to exact 1080x1920
            scale = max(W / bg_source.w, H / bg_source.h)
            bg_resized = bg_source.resized(scale)
            bg_cropped = bg_resized.cropped(
                x_center=bg_resized.w / 2,
                y_center=bg_resized.h / 2,
                width=W,
                height=H,
            )
            if bg_cropped.duration < total_dur:
                loops = int(total_dur // bg_cropped.duration) + 1
                bg_looped = concatenate_videoclips([bg_cropped] * loops).subclipped(0, total_dur)
            else:
                bg_looped = bg_cropped.subclipped(0, total_dur)

            final = CompositeVideoClip([bg_looped, foreground], size=(W, H))
        else:
            final = CompositeVideoClip([foreground], size=(W, H))

        final.write_videofile(
            str(out_path),
            fps=30,
            codec="libx264",
            audio_codec="aac",
            preset="medium",
            threads=2,
            logger=None,
            temp_audiofile=str(tmp / "mix.m4a"),
            ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart"],
        )
        final.close()
    finally:
        for c in scene_clips:
            try:
                c.close()
            except Exception:
                pass
        if bg_source is not None:
            try:
                bg_source.close()
            except Exception:
                pass


# ---------- Metadata ----------
def write_meta(data: dict, stem: str):
    title = data["yt_title"] if "#shorts" in data["yt_title"].lower() else f"{data['yt_title']} #Shorts"
    tags = " ".join(data["hashtags"])
    yt = f"TITLE:\n{title}\n\nDESCRIPTION:\n{data['yt_description']}\n\n{tags}\n"
    ig = f"CAPTION:\n{data['ig_caption']}\n\nHASHTAGS:\n{tags}\n"
    (OUT / f"{stem}_youtube.txt").write_text(yt, encoding="utf-8")
    (OUT / f"{stem}_instagram.txt").write_text(ig, encoding="utf-8")
    (OUT / f"{stem}_raw.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY missing")

    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    now = dt.datetime.now(ist)
    # Pick topic using day + hour so manual re-runs also produce fresh topics
    idx = (now.toordinal() + now.hour) % len(TOPICS)
    item = TOPICS[idx]
    log.info("Lang=%s | Category=%s | Topic=%s | Pexels=%s", LANG, item["category"], item["topic"], bool(PEXELS_KEY))

    data = generate_script(genai.Client(api_key=key), item)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"{now.strftime('%Y-%m-%d_%H%M')}_{LANG}"
    mp4 = OUT / f"{stem}.mp4"

    try:
        with tempfile.TemporaryDirectory(prefix="agent_") as t:
            build_video(item, data, Path(t), mp4)
        write_meta(data, stem)
    except Exception:
        mp4.unlink(missing_ok=True)
        raise

    log.info("Done: %s", mp4)


if __name__ == "__main__":
    main()
