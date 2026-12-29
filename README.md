# Automated R&D Podcast & Video Pipeline

An end-to-end Python pipeline that researches daily peer-reviewed breakthroughs in **Materials Science**, **Automated Robotics**, and **Synthetic Biology**, writes long-form TTS-ready scripts with verified ACS citations, generates custom cover art locally, synthesizes narration via local 3B-parameter TTS, renders waveform videos, and publishes to YouTube.

## Architecture

```text
Gemini (Search + Grounding) ──► Script + ACS References + Structured Metadata (Pydantic)
                                        │
        ┌───────────────────────────────┴───────────────────────────────┐
        ▼                                                               ▼
SDXL-Turbo (Local GPU)                                       history.json (Deduplication)
4-step 1280x720 + Pillow Typography                          Blocks repeat DOIs/titles/covers
        │                                                               │
        └───────────────────────────────┬───────────────────────────────┘
                                        ▼
                       Orpheus-3B TTS (Local, orpheus_cpp)
                    Per-chunk .npy disk caching + 24kHz MP3
                                        │
                                        ▼
                        FFmpeg (Live Waveform + H.264/AAC)
                                        │
                                        ▼
                     YouTube Data API v3 (+ Custom Thumbnail)
