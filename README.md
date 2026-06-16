# Revelio

**Deep Forensic Media Restoration App**

React + Vite application featuring:
- Claude AI (Sonnet) powered forensic analysis for images and videos
- 9-step canvas-based image restoration pipeline
- Multi-frame video analysis
- EXIF metadata extraction (via piexifjs)
- FFmpeg.wasm for client-side audio noise reduction

## Features
- Upload images or videos
- Automatic deep analysis
- Interactive before/after comparison
- Fine-tune restoration parameters
- Audio cleanup for videos

## Setup

```bash
npm install
```

Create a `.env` file in the root:

```
VITE_ANTHROPIC_API_KEY=sk-ant-...
```

Get your key from https://console.anthropic.com/

Then:

```bash
npm run dev
```

Open http://localhost:5173

## Notes
- The UI is partially implemented in this commit (core logic complete, full beautiful UI from original spec in progress).
- FFmpeg loads on first video audio restore (~20-30s first time).
- For production, consider backend proxy for API key.

## Deployment
Recommended: Vercel (free tier excellent for Vite).

See previous conversation for detailed Vercel deploy guide.

## License
MIT (or your choice)