# GymBuddy (fal.ai + Gemini)

Equipment photo → 2D trainer image → 3D avatar with body + equipment mesh.

## Pipeline

1. **Gemini 2.5 Flash** generates a 2D image of a trainer performing the correct exercise on the equipment
2. **fal.ai SAM-3** reconstructs 3D body mesh, equipment mesh, and aligns them into a unified scene (GLB)

## Setup

```bash
cd ~/Downloads/falai
python3 -m venv venv
venv/bin/pip install google-genai fal-client
```

Create a `.env` file:
```
GEMINI_API_KEY=your_gemini_key
FAL_KEY=your_fal_key
```

## Usage

### Option 1: CLI

```bash
venv/bin/python3 pipeline.py --image equipment.png
venv/bin/python3 pipeline.py --image equipment.png --equipment-prompt "lat pulldown machine"
```

### Option 2: REST API (client/server)

**Terminal 1 — start the server:**
```bash
cd ~/Downloads/falai
venv/bin/python3 api_server.py
```

**Terminal 2 — send a request:**
```bash
cd ~/Downloads/falai

# Create the JSON payload with base64-encoded image
python3 -c "
import base64, json
img = base64.b64encode(open('image2.png', 'rb').read()).decode()
json.dump({'image': img, 'equipment_prompt': 'lat pulldown machine'}, open('/tmp/req.json', 'w'))
"

# Send it
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d @/tmp/req.json
```

**Response:**
```json
{
  "body_mesh_url": "https://v3b.fal.media/files/...",
  "scene_url": "https://v3b.fal.media/files/...",
  "focal_length": 1234.5,
  "cost": 0.06,
  "processing_time": "55.40 seconds",
  "total_pipeline_time": "78.61 seconds"
}
```

### API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/generate` | POST | Run full pipeline. Body: JSON with `image` (base64) and optional `equipment_prompt` |
| `/health` | GET | Health check |

## Cost

| Step | Cost |
|------|------|
| 2D generation (Gemini) | ~$0.04 |
| 3D reconstruction (fal.ai × 3 calls) | ~$0.06 |
| **Total per run** | **~$0.10** |
