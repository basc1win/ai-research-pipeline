# Automated R&D Podcast & Video Pipeline

An end-to-end Python pipeline that researches daily peer-reviewed breakthroughs in **Materials Science**, **Automated Robotics**, and **Synthetic Biology**, writes long-form TTS-ready scripts with verified ACS citations, generates custom cover art locally, synthesizes narration via local 3B-parameter TTS, renders waveform videos, and publishes to YouTube.

## Architecture

```mermaid
flowchart TD
    A[Load history.json<br/>Previous DOIs, Titles & Covers] --> B{Saved Script<br/>Exists Today?}
    B -- Yes --> C[Reuse Local Script & Metadata]
    B -- No --> D[Gemini + Google Search Grounding<br/>Script + ACS Refs + Pydantic Metadata]
    D --> E[Save _script.txt locally]
    C --> F{Saved Cover<br/>Exists Today?}
    E --> F

    F -- Yes --> G[Reuse Local _cover.jpg]
    F -- No --> H[SDXL-Turbo<br/>4-Step 1280x720 Generation]
    H --> I[Gemini Vision Critique Loop<br/>Score 1-10 & Refine Prompt]
    I -- Score < 8 (max 2-3x) --> H
    I -- Score >= 8 --> J[Pillow Typography Overlay<br/>Gradient, Badge & Headline]
    J --> K[Explicit VRAM Flush<br/>del pipe + gc.collect + empty_cache]
    K --> G

    G --> L{Saved MP3<br/>Exists Today?}
    L -- Yes --> M[Reuse Local .mp3]
    L -- No --> N[Orpheus-3B TTS via orpheus_cpp<br/>Per-Chunk .npy Disk Cache]
    N --> O[FFmpeg Encode<br/>24kHz WAV to 192k MP3]
    O --> M

    M --> P[FFmpeg Video Render<br/>Live Waveform + H.264/AAC]
    P --> Q[YouTube Data API v3<br/>Upload Video + Custom Thumbnail]
    Q --> R[Update history.json<br/>Deduplicate Future Runs]
```
