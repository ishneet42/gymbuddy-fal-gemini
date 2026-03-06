import os
import time
from pathlib import Path
import fal_client

# Load .env from the same directory as this file
_env = Path(__file__).parent / ".env"
if _env.exists():
    for _line in _env.read_text().splitlines():
        if _line.strip() and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

def create_3d_scene(image_url, equipment_prompt="gym equipment"):
    """Generate complete 3D scene from single image.

    Args:
        image_url: URL of the uploaded trainer image.
        equipment_prompt: Description of the gym equipment in the image
                          (e.g. "barbell", "treadmill", "bench press").
                          Used to reconstruct the equipment mesh for alignment.
    """
    start_time = time.time()
    try:
        # Reconstruct human body
        body_result = fal_client.subscribe(
            "fal-ai/sam-3/3d-body",
            arguments={
                "image_url": image_url,
            }
        )

        # Reconstruct equipment mesh for spatial alignment with the trainer
        object_result = fal_client.subscribe(
            "fal-ai/sam-3/3d-objects",
            arguments={
                "image_url": image_url,
                "prompt": equipment_prompt
            }
        )
        # print("object result", object_result)

        # Align into unified scene
        scene_result = fal_client.subscribe(
            "fal-ai/sam-3/3d-align",
            arguments={
                "image_url": image_url,
                "body_mesh_url": body_result["model_glb"]["url"],
                "object_mesh_url": object_result["model_glb"]["url"],
                "focal_length": body_result["metadata"]["people"][0]["focal_length"]
            }
        )

        elapsed_time = time.time() - start_time
        return {
            "body_mesh_url": body_result["model_glb"]["url"],
            "scene_url": scene_result["scene_glb"]["url"],
            "focal_length": body_result["metadata"]["people"][0]["focal_length"],
            "cost": 0.06,  # $0.02 * 3 components
            "processing_time": f"{elapsed_time:.2f} seconds"
        }

    except Exception as e:
        # 400: Invalid image format/quality
        # 422: Segmentation failure (no objects/people detected)
        if hasattr(e, 'status_code'):
            if e.status_code == 422:
                # Retry with explicit mask or different prompt
                pass
        raise


if __name__ == "__main__":
    url = fal_client.upload_file("test.png")
    result = create_3d_scene(url)
    print("Body Mesh URL:", result["body_mesh_url"])
    print("Scene URL:", result["scene_url"])
    print("Processing Time:", result["processing_time"])