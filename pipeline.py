"""
End-to-end pipeline: equipment image → 2D trainer → 3D VR scene.

Usage:
    python3 pipeline.py --image equipment.png
    python3 pipeline.py --image equipment.png --equipment-prompt "treadmill"
"""

import argparse
import time

import fal_client

import importlib

from generate_2d import generate_trainer_image

_3d = importlib.import_module("3d")
create_3d_scene = _3d.create_3d_scene


def run_pipeline(equipment_image: str, equipment_prompt: str = "gym equipment") -> dict:
    """Run the full pipeline from equipment photo to 3D scene.

    Args:
        equipment_image: Path to the gym equipment photo.
        equipment_prompt: Description of the equipment for 3D reconstruction.

    Returns:
        Dict with body_mesh_url, scene_url, and processing_time.
    """
    overall_start = time.time()

    # Step 1: Generate 2D trainer image
    print(f"[1/3] Generating 2D trainer image from {equipment_image}...")
    trainer_path = generate_trainer_image(equipment_image)
    print(f"      Saved to {trainer_path}")

    # Step 2: Upload to fal.ai
    print("[2/3] Uploading trainer image...")
    image_url = fal_client.upload_file(trainer_path)
    print(f"      Uploaded: {image_url}")

    # Step 3: Create 3D scene
    print("[3/3] Building 3D scene (body mesh + equipment + alignment)...")
    result = create_3d_scene(image_url, equipment_prompt=equipment_prompt)

    total_time = time.time() - overall_start
    result["total_pipeline_time"] = f"{total_time:.2f} seconds"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Equipment image → 3D VR trainer scene")
    parser.add_argument("--image", required=True, help="Path to gym equipment photo")
    parser.add_argument("--equipment-prompt", default="gym equipment",
                        help="Equipment description for 3D reconstruction (e.g. 'treadmill')")
    args = parser.parse_args()

    result = run_pipeline(args.image, args.equipment_prompt)

    print("\n--- Results ---")
    print("Body Mesh URL:", result["body_mesh_url"])
    print("Scene URL:    ", result["scene_url"])
    print("Focal Length: ", result.get("focal_length", "N/A"))
    print("3D Time:      ", result["processing_time"])
    print("Total Time:   ", result["total_pipeline_time"])
