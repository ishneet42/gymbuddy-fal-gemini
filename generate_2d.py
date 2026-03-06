"""
Pipeline Step 1: 2D trainer image generation using Gemini.

Takes a gym equipment image, returns a 2D image of a trainer
demonstrating the correct exercise on that equipment with proper form.
The generated image feeds directly into 3d.py for avatar creation.

Usage:
    export GEMINI_API_KEY="your_key_here"
    python3 generate_2d.py
"""

import mimetypes
import os
from pathlib import Path
from google import genai
from google.genai import types

# Load .env from the same directory as this file
_env = Path(__file__).parent / ".env"
if _env.exists():
    for _line in _env.read_text().splitlines():
        if _line.strip() and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

TRAINER_PROMPT = (
    "Analyze the attached image of gym equipment. Identify the specific machine "
    "shown and the single most commonly performed exercise on it. Choose only the "
    "primary, most popular exercise — not a variation or alternative. "
    "CRITICAL — Body orientation: Look at where the seat, handles, and weight "
    "stack are positioned in the image. The person MUST sit on the seat facing "
    "toward the handles/bar. On a lat pulldown machine, the person sits on the "
    "seat pad facing the weight stack and cable, reaching UP to grip the wide bar "
    "above their head, and pulling it DOWN to chest level. Their back faces the "
    "viewer if the weight stack faces the viewer. Their chest faces the weight "
    "stack. Do NOT place the person facing away from the machine. "
    "Based off this image, the exact gym machine, background environment, "
    "flooring, and lighting must remain completely unchanged. The person is "
    "demonstrating perfect professional form with correct anatomical alignment, "
    "straight posture, and engaged muscles appropriate for this exercise. They are "
    "wearing fitted, athletic wear that clearly define limb structure and joint "
    "positions. The shot is photorealistic, full-body, in sharp focus, with "
    "lighting consistent with the original scene. No additional equipment or people."
)


def generate_trainer_image(equipment_image_path: str, output_path: str = "trainer_2d.png") -> str:
    """
    Generate a 2D image of a trainer on the given gym equipment.

    Args:
        equipment_image_path: Local path to the gym equipment photo.
        output_path: Where to save the generated image.

    Returns:
        Path to the saved output image.

    Raises:
        FileNotFoundError: If equipment_image_path does not exist.
        RuntimeError: If Gemini returns no image in its response.
        EnvironmentError: If GEMINI_API_KEY is not set.
    """
    if not os.path.exists(equipment_image_path):
        raise FileNotFoundError(f"Equipment image not found: {equipment_image_path}")

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client(api_key=api_key)

    with open(equipment_image_path, "rb") as f:
        image_bytes = f.read()

    # Detect mime type from extension
    mime_type = mimetypes.guess_type(equipment_image_path)[0] or "image/png"

    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                types.Part.from_text(text=TRAINER_PROMPT),
            ],
        ),
    ]

    config = types.GenerateContentConfig(
        temperature=0.0,
        response_modalities=["IMAGE", "TEXT"],
    )

    # Use streaming to get raw binary data (matches Gemini playground behavior)
    for chunk in client.models.generate_content_stream(
        model="gemini-2.5-flash-image",
        contents=contents,
        config=config,
    ):
        if chunk.parts is None:
            continue
        if chunk.parts[0].inline_data and chunk.parts[0].inline_data.data:
            with open(output_path, "wb") as out:
                out.write(chunk.parts[0].inline_data.data)
            return output_path

    raise RuntimeError(
        "Gemini returned no image. Check that the model supports image generation "
        "and that the input image is valid."
    )


if __name__ == "__main__":
    output = generate_trainer_image("image2.png", output_path="trainer_2d.png")
    print(f"Trainer image saved to: {output}")
    print("Next step: pass this image to 3d.py → create_3d_scene()")
