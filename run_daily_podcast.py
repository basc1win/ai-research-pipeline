import json
import gc
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import soundfile as sf
import torch
from diffusers import AutoPipelineForText2Image
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from orpheus_cpp import OrpheusCpp
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

# --- CONFIGURATION ---
TIMEZONE = ZoneInfo("America/New_York")
TODAY_STR = datetime.now(TIMEZONE).strftime("%B %d, %Y")
OUTPUT_DIR = os.path.join(os.getcwd(), "output_episodes")
os.makedirs(OUTPUT_DIR, exist_ok=True)
HISTORY_FILE = os.path.join(OUTPUT_DIR, "history.json")

EPISODES = [
    {
        "key": "materials",
        "badge": "MATERIALS SCIENCE // DAILY",
        "domain": "Materials Science",
        "voice": "dan",
        "accent_color": (56, 189, 248),  # Cyan
        "style_wrapper": (
            "macro studio photography, warm amber and cool teal rim lighting, "
            "shallow depth of field, dark moody lab background, sharp focus, 35mm lens"
        ),
        "focus": "technical mechanisms, synthesis and process parameters, and R&D implications",
    },
    {
        "key": "robotics",
        "badge": "AUTOMATED ROBOTICS // DAILY",
        "domain": "Automated Robotics and Self-Driving Laboratories",
        "voice": "tara",
        "accent_color": (251, 146, 60),  # Amber
        "style_wrapper": (
            "industrial product photography, crisp cyan and white studio lighting, "
            "shallow depth of field, dark matte slate background, metallic textures, sharp focus"
        ),
        "focus": "control architectures, hardware and kinematic mechanisms, quantitative throughput or yield parameters, and R&D implications",
    },
    {
        "key": "synbio",
        "badge": "SYNTHETIC BIOLOGY // DAILY",
        "domain": "Automated Synthetic Biology and Biofoundries",
        "voice": "leo",
        "accent_color": (52, 211, 153),  # Emerald
        "style_wrapper": (
            "macro scientific photography, bioluminescent emerald and deep violet lighting, "
            "glassware refraction, shallow depth of field, dark moody background, sharp focus"
        ),
        "focus": "molecular mechanisms, bioprocess and automation parameters, quantitative titers or yields, and R&D implications",
    },
]

PROMPT_TEMPLATE = """Provide a high-density, conversational single-host spoken-word podcast script (targeting 2,500–3,000 words, ~15–20 minutes read aloud) covering the newest breakthroughs and peer-reviewed research in the past day in {domain}.

Write specifically for natural text-to-speech playback:
- Use flowing, engaging narrative paragraphs.
- Spell out chemical formulas, symbols, and units naturally (for example, write "milliliters per minute" instead of "mL/min" and "polyethylene glycol" instead of "PEG" on first mention).
- Avoid tables, bulleted lists, or visual markdown inside the spoken script.
- Eliminate all podcast fluff, banter, throat-clearing, and repetitive recaps.
- Dive straight into 4–5 distinct, information-dense case studies covering {focus}.
- Do NOT put in-text numbered citations (like [1], (1), or superscript numbers) anywhere inside the spoken script body. Only place the numbered list under `### References` at the very end.

Citation Rules (Strict ACS Format):
- Verify every technical claim, process method, and recent research finding via search.
- Never invent or guess DOIs, URLs, page numbers, or publication years.
- Weave author and journal attributions naturally into the narration.
- At the very end of your response, include the exact heading `### References` followed by a clean numbered list in strict American Chemical Society (ACS) format with verified DOIs or URLs.
"""


class EpisodePackaging(BaseModel):
    seo_title: str = Field(
        description="A specific, search-friendly YouTube video title (max 75 chars) highlighting the top breakthrough in the script."
    )
    cover_headline: str = Field(
        description="A bold, punchy 3-to-5 word headline for the thumbnail image (e.g., 'Self-Healing Hydrogel Lattices')."
    )
    image_subject: str = Field(
        description=(
            "ONE concrete, physical, photographable object or close-up lab scene representing the top breakthrough. "
            "Max 18 words. No abstract words (like 'breakthrough', 'AI', 'future'). No text, labels, or screens. "
            "No human faces (gloved hands or silhouettes are okay)."
        )
    )
def load_history() -> dict:
    """Loads previously covered titles, headlines, image prompts, and references per domain."""
    if not os.path.exists(HISTORY_FILE):
        return {ep["key"]: {"titles": [], "headlines": [], "image_subjects": [], "refs": []} for ep in EPISODES}
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_to_history(ep_key: str, seo_title: str, cover_headline: str, image_subject: str, refs: str) -> None:
    """Appends an episode's metadata and references to history.json (deduplicated)."""
    history = load_history()
    entry = history.setdefault(ep_key, {"titles": [], "headlines": [], "image_subjects": [], "refs": []})

    if seo_title and seo_title not in entry["titles"]:
        entry["titles"].append(seo_title)
    if cover_headline and cover_headline not in entry["headlines"]:
        entry["headlines"].append(cover_headline)
    if image_subject and image_subject not in entry["image_subjects"]:
        entry["image_subjects"].append(image_subject)

    # Extract individual reference lines / DOIs to block duplicate papers
    for line in refs.splitlines():
        clean_line = line.strip()
        if clean_line and clean_line not in entry["refs"]:
            entry["refs"].append(clean_line)

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def generate_script_and_metadata(
    client: genai.Client, episode: dict, history: dict
) -> tuple[str, str, EpisodePackaging]:
    """Generates the script via Gemini 3.8 Flash + Search, then extracts visual/SEO metadata."""
    ep_hist = history.get(episode["key"], {})
    past_titles = ep_hist.get("titles", [])[-20:]
    past_headlines = ep_hist.get("headlines", [])[-20:]
    past_subjects = ep_hist.get("image_subjects", [])[-20:]
    past_refs = ep_hist.get("refs", [])[-30:]

    avoid_block = ""
    if past_titles or past_refs:
        avoid_block = "\n\nDO NOT REPEAT ANY OF THESE PREVIOUSLY COVERED ARTICLES, TITLES, OR THUMBNAILS:\n"
        if past_refs:
            avoid_block += "- Already covered papers/references:\n  " + "\n  ".join(past_refs) + "\n"
        if past_titles:
            avoid_block += "- Already used video titles:\n  " + "\n  ".join(past_titles) + "\n"

    prompt = PROMPT_TEMPLATE.format(domain=episode["domain"], focus=episode["focus"]) + avoid_block
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.3,
        ),
    )
    full_text = response.text or ""

    parts = re.split(r"\n#{1,3}\s*References\s*\n", full_text, maxsplit=1, flags=re.IGNORECASE)
    spoken_script = parts[0].strip()
    spoken_script = re.sub(r"[#*`]+", "", spoken_script)
    spoken_script = re.sub(r"\s*\[(?:\d+(?:\s*[-–,]\s*\d+)*)\]", "", spoken_script)
    spoken_script = re.sub(r"\s*\((?:\d+(?:\s*[-–,]\s*\d+)*)\)", "", spoken_script)
    spoken_script = re.sub(r"([.!?])\d{1,2}(?=\s|$)", r"\1", spoken_script)
    spoken_script = re.sub(r"\s+([.,!?;:])", r"\1", spoken_script)
    spoken_script = re.sub(r" {2,}", " ", spoken_script)
    references = parts[1].strip() if len(parts) > 1 else "No verified references returned."

    # Also tell the metadata generator which headlines/thumbnail subjects were already used
    meta_avoid = ""
    if past_headlines or past_subjects:
        meta_avoid = (
            f"\n\nAvoid reusing these previous cover headlines: {past_headlines}\n"
            f"Avoid reusing these previous thumbnail subjects: {past_subjects}\n"
        )

    meta_response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=(
            "Based on this podcast script, generate an SEO YouTube title, a 3-5 word cover headline, "
            "and ONE concrete physical object/lab scene (max 18 words, no faces, no text) for the thumbnail:"
            f"{meta_avoid}\n\n{spoken_script[:4000]}"
        ),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EpisodePackaging,
            temperature=0.4,
        ),
    )
    packaging = EpisodePackaging.model_validate_json(meta_response.text)
    return spoken_script, references, packaging
def generate_all_covers(episodes_data: list[dict], work_dir: str) -> None:
    """Loads SDXL-Turbo on GTX 1080 once, renders cohesive covers, stamps typography, and flushes VRAM."""
    print("Loading SDXL-Turbo onto GTX 1080 for cover generation...")
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo",
        torch_dtype=torch.float16,
        variant="fp16",
    )
    pipe.enable_attention_slicing()
    pipe.to("cuda")

    for item in episodes_data:
        ep = item["episode"]
        pkg: EpisodePackaging = item["packaging"]

        # Combine unique concrete subject + locked category style (stays well under 77-token CLIP limit)
        subject_clean = pkg.image_subject.strip().rstrip(".")
        full_prompt = f"Close-up photo of {subject_clean}, {ep['style_wrapper']}"
        item["final_image_prompt"] = full_prompt

        raw_img = pipe(
            prompt=full_prompt,
            num_inference_steps=4,
            guidance_scale=0.0,
            width=1280,
            height=720,
        ).images[0]

        cover_path = os.path.join(work_dir, f"{ep['key']}_cover.jpg")
        stamp_thumbnail_typography(raw_img, ep["badge"], pkg.cover_headline, ep["accent_color"], cover_path)
        item["cover_path"] = cover_path
        print(f"Generated custom cover for {ep['key']}: {pkg.cover_headline}")
        print(f"  -> Prompt used: {full_prompt}")

    # Free all 8 GB VRAM before Orpheus TTS runs (without dumping to system RAM via .to("cpu"))
    del pipe
    gc.collect()
    torch.cuda.empty_cache()


def stamp_thumbnail_typography(
    base_img: Image.Image, badge: str, headline: str, accent_color: tuple[int, int, int], out_path: str
) -> None:
    """Adds a dark bottom gradient, category badge, date, and bold headline using Pillow."""
    img = base_img.convert("RGBA")
    width, height = img.size

    # Dark gradient overlay on bottom half so white text is always crisp
    gradient = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw_grad = ImageDraw.Draw(gradient)
    for y in range(int(height * 0.35), height):
        alpha = int(230 * ((y - height * 0.35) / (height * 0.65)))
        draw_grad.line([(0, y), (width, y)], fill=(10, 14, 23, alpha))
    img = Image.alpha_composite(img, gradient)

    draw = ImageDraw.Draw(img)
    try:
        font_badge = ImageFont.truetype("arialbd.ttf", 28)
        font_title = ImageFont.truetype("arialbd.ttf", 68)
    except OSError:
        font_badge = font_title = ImageFont.load_default()

    # Accent bar + category badge
    draw.rectangle([(60, 445), (72, 485)], fill=accent_color)
    draw.text((88, 448), f"{badge}  •  {TODAY_STR.upper()}", font=font_badge, fill=accent_color)

    # Wrap headline to max 2 lines
    words = headline.upper().split()
    mid = max(1, len(words) // 2) if len(words) > 3 else len(words)
    lines = [" ".join(words[:mid])]
    if mid < len(words):
        lines.append(" ".join(words[mid:]))

    y_text = 505
    for line in lines:
        draw.text((60, y_text), line, font=font_title, fill=(255, 255, 255))
        y_text += 78

    img.convert("RGB").save(out_path, "JPEG", quality=92, optimize=True)


def chunk_text_for_orpheus(text: str, max_chars: int = 280) -> list[str]:
    """Splits a long script into natural sentence chunks for consistent Orpheus-3B prosody."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, current = [], ""
    for sent in sentences:
        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


def synthesize_local_audio(orpheus: OrpheusCpp, text: str, voice: str, out_mp3: str) -> str:
    """Synthesizes 24kHz audio with per-chunk disk caching so crashes never lose progress."""
    if os.path.exists(out_mp3):
        print(f"  Audio already exists ({os.path.basename(out_mp3)}) — skipping TTS.", flush=True)
        return out_mp3

    chunk_dir = out_mp3.replace(".mp3", "_chunks")
    os.makedirs(chunk_dir, exist_ok=True)

    audio_segments = []
    chunks = chunk_text_for_orpheus(text)
    sample_rate = 24000

    for i, chunk in enumerate(chunks, 1):
        if not chunk.strip():
            continue

        chunk_file = os.path.join(chunk_dir, f"chunk_{i:03d}.npy")
        if os.path.exists(chunk_file):
            print(f"  Chunk {i}/{len(chunks)} (cached)...", flush=True)
            chunk_audio = np.load(chunk_file)
        else:
            print(f"  Chunk {i}/{len(chunks)}...", flush=True)
            buffer = []
            for sr, audio_chunk in orpheus.stream_tts_sync(chunk, options={"voice_id": voice}):
                sample_rate = sr
                buffer.append(np.squeeze(audio_chunk))
            if not buffer:
                continue
            chunk_audio = np.concatenate(buffer).astype(np.float32)
            if np.max(np.abs(chunk_audio)) > 1.5:
                chunk_audio = chunk_audio / 32768.0
            # Save immediately to disk so progress survives crashes/stalls
            np.save(chunk_file, chunk_audio)

        audio_segments.append(chunk_audio)
        audio_segments.append(np.zeros(int(sample_rate * 0.18), dtype=np.float32))

    full_audio = np.concatenate(audio_segments)
    temp_wav = out_mp3.replace(".mp3", ".wav")
    sf.write(temp_wav, full_audio, sample_rate)

    subprocess.run(
        ["ffmpeg", "-y", "-i", temp_wav, "-codec:a", "libmp3lame", "-b:a", "192k", out_mp3],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.remove(temp_wav)
    shutil.rmtree(chunk_dir, ignore_errors=True)  # Clean up chunk cache after MP3 is built
    return out_mp3

def load_saved_episode_data(episode: dict, date_slug: str) -> dict | None:
    """Loads previously saved script metadata & text if already generated today."""
    base_out = os.path.join(OUTPUT_DIR, f"{date_slug}_{episode['key']}")
    script_txt_path = f"{base_out}_script.txt"
    cover_path = f"{base_out}_cover.jpg"

    if not os.path.exists(script_txt_path):
        return None

    with open(script_txt_path, "r", encoding="utf-8") as f:
        raw = f.read()

    # Parse header saved by the script writer
    title_match = re.search(r"^TITLE:\s*(.*)$", raw, re.MULTILINE)
    headline_match = re.search(r"^COVER HEADLINE:\s*(.*)$", raw, re.MULTILINE)
    prompt_match = re.search(r"^IMAGE PROMPT:\s*(.*)$", raw, re.MULTILINE)

    seo_title = title_match.group(1).strip() if title_match else f"{episode['domain']} Daily Update"
    cover_headline = headline_match.group(1).strip() if headline_match else episode["domain"]
    final_image_prompt = prompt_match.group(1).strip() if prompt_match else ""

    # Split body after the "===..." divider
    body = raw.split("=" * 60, 1)[1].strip() if "=" * 60 in raw else raw
    parts = re.split(r"\n#{1,3}\s*References\s*\n", body, maxsplit=1, flags=re.IGNORECASE)
    spoken_script = parts[0].strip()
    refs = parts[1].strip() if len(parts) > 1 else "No verified references returned."

    packaging = EpisodePackaging(
        seo_title=seo_title,
        cover_headline=cover_headline,
        image_subject=final_image_prompt or f"Close-up laboratory scene of {episode['domain']}",
    )

    data = {
        "episode": episode,
        "script": spoken_script,
        "refs": refs,
        "packaging": packaging,
        "final_image_prompt": final_image_prompt,
    }
    if os.path.exists(cover_path):
        data["cover_path"] = cover_path
    return data


def render_video_with_waveform(cover_path: str, audio_path: str, work_dir: str, key: str) -> str:
    """Combines the custom cover with a subtle live audio waveform so YouTube sees dynamic motion."""
    output_mp4 = os.path.join(work_dir, f"{key}.mp4")
    filter_complex = (
        "[1:a]showwaves=s=1280x90:mode=cline:rate=24:colors=white@0.75[wave];"
        "[0:v][wave]overlay=0:H-95:format=auto[outv]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1", "-framerate", "24", "-i", cover_path,
            "-i", audio_path, "-filter_complex", filter_complex,
            "-map", "[outv]", "-map", "1:a",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "192k", "-pix_fmt", "yuv420p",
            "-shortest", output_mp4,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return output_mp4


def get_youtube_client():
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YOUTUBE_CLIENT_ID"],
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    return build("youtube", "v3", credentials=creds)


def upload_to_youtube(youtube, video_path: str, cover_path: str, title: str, references: str, domain: str):
    description = (
        f"Daily technical deep dive in {domain} ({TODAY_STR}).\n\n"
        f"VERIFIED ACS REFERENCES:\n{references}\n\n"
        f"Note: Synthesized from peer-reviewed literature via automated R&D pipeline."
    )

    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": ["Science", "Engineering", "Research", domain],
            "categoryId": "28",
        },
        "status": {
            "privacyStatus": os.environ.get("YOUTUBE_PRIVACY", "private"),
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True,
        },
    }

    media = MediaFileUpload(video_path, mimetype="video/mp4", resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        _, response = request.next_chunk()
    video_id = response["id"]

    # Set the custom generated cover as the YouTube thumbnail
    youtube.thumbnails().set(
        videoId=video_id,
        media_body=MediaFileUpload(cover_path, mimetype="image/jpeg"),
    ).execute()
    print(f"Uploaded '{title}' + Custom Thumbnail -> Video ID: {video_id}")


def main():
    gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    youtube = get_youtube_client()
    date_slug = datetime.now(TIMEZONE).strftime("%Y-%m-%d")
    history = load_history()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work_dir:
        # 1. Load saved scripts or generate new ones via Gemini
        episodes_data = []
        for episode in EPISODES:
            saved = load_saved_episode_data(episode, date_slug)
            if saved:
                print(f"Reusing saved script for {episode['key']}...")
                episodes_data.append(saved)
            else:
                print(f"Researching & writing script for {episode['key']}...")
                script, refs, packaging = generate_script_and_metadata(gemini_client, episode, history)
                episodes_data.append({
                    "episode": episode,
                    "script": script,
                    "refs": refs,
                    "packaging": packaging,
                })

        # 2. Only run SDXL-Turbo for episodes that don't already have a saved cover
        missing_covers = [item for item in episodes_data if not item.get("cover_path")]
        if missing_covers:
            generate_all_covers(missing_covers, work_dir)
        else:
            print("All covers already exist locally — skipping SDXL-Turbo to save VRAM & RAM.")

        # 3. Ensure VRAM is clean, then load Orpheus-3B
        gc.collect()
        torch.cuda.empty_cache()

        tts_pipeline = OrpheusCpp(verbose=False, lang="en", n_gpu_layers=16)

        for item in episodes_data:
            ep = item["episode"]
            pkg: EpisodePackaging = item["packaging"]
            base_out = os.path.join(OUTPUT_DIR, f"{date_slug}_{ep['key']}")

            # Save permanent copy of the script if it doesn't exist yet
            script_txt_path = f"{base_out}_script.txt"
            if not os.path.exists(script_txt_path):
                with open(script_txt_path, "w", encoding="utf-8") as f:
                    f.write(f"TITLE: {pkg.seo_title}\n")
                    f.write(f"COVER HEADLINE: {pkg.cover_headline}\n")
                    f.write(f"IMAGE PROMPT: {item.get('final_image_prompt', '')}\n")
                    f.write("=" * 60 + "\n\n")
                    f.write(item["script"])
                    f.write("\n\n### References\n" + item["refs"] + "\n")

            saved_cover_path = f"{base_out}_cover.jpg"
            if os.path.abspath(item["cover_path"]) != os.path.abspath(saved_cover_path):
                os.makedirs(os.path.dirname(saved_cover_path), exist_ok=True)
                shutil.copy2(item["cover_path"], saved_cover_path)

            mp3_path = f"{base_out}.mp3"
            print(f"Synthesizing audio & rendering video for {ep['key']}...")
            synthesize_local_audio(tts_pipeline, item["script"], ep["voice"], mp3_path)
            mp4_path = render_video_with_waveform(saved_cover_path, mp3_path, work_dir, ep["key"])

            full_title = f"{pkg.seo_title} — {TODAY_STR}"
            upload_to_youtube(youtube, mp4_path, saved_cover_path, full_title, item["refs"], ep["domain"])
            save_to_history(ep["key"], pkg.seo_title, pkg.cover_headline, pkg.image_subject, item["refs"])


if __name__ == "__main__":
    main()
