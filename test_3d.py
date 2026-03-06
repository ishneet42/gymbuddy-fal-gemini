"""
Tests to verify the 3D pipeline makes only the minimum necessary API calls.

Each fal.ai API call costs ~$0.02. This suite ensures we never make more
calls than needed, without affecting the quality of 3D generation.

Strategy:
  3d.py has top-level code that runs on import (upload_file + create_3d_scene).
  We inject a mock fal_client into sys.modules BEFORE importing, so every call
  is captured and inspectable.
"""

import sys
import importlib.util
import unittest
from unittest.mock import MagicMock

# ── Constants ─────────────────────────────────────────────────────────────────

MODULE_PATH  = "/Users/ishneetkaurchadha/Downloads/falai/3d.py"
UPLOADED_URL = "https://fal.media/test_uploaded.png"
BODY_URL     = "https://fal.media/body.glb"
OBJECT_URL   = "https://fal.media/object.glb"
SCENE_URL    = "https://fal.media/scene.glb"
FOCAL_LEN    = 800.0

# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_mock_fal(subscribe_side_effect=None):
    """Build a mock fal_client with realistic happy-path return values."""
    mock = MagicMock()
    mock.upload_file.return_value = UPLOADED_URL
    mock.subscribe.side_effect = subscribe_side_effect or [
        # 3d-body
        {"model_glb": {"url": BODY_URL},
         "metadata": {"people": [{"focal_length": FOCAL_LEN}]}},
        # 3d-objects
        {"model_glb": {"url": OBJECT_URL}},
        # 3d-align
        {"scene_glb": {"url": SCENE_URL}},
    ]
    return mock


def _run_module(mock_fal):
    """
    Inject mock_fal then execute 3d.py from disk.
    Executing the module runs the top-level code (upload_file + create_3d_scene),
    which is exactly what happens in production.
    Raises whatever the module raises so error-path tests work correctly.
    """
    sys.modules["fal_client"] = mock_fal
    sys.modules.pop("module_3d", None)   # force fresh load each test

    spec = importlib.util.spec_from_file_location("module_3d", MODULE_PATH)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # top-level code runs here
    return mod


# ── Test Suite ────────────────────────────────────────────────────────────────

class TestMinimumAPICalls(unittest.TestCase):
    """Guard against accidental extra API calls that inflate cost."""

    # ── Upload ────────────────────────────────────────────────────────────────

    def test_image_uploaded_exactly_once(self):
        """
        The source image must be uploaded once and its CDN URL reused.
        Re-uploading the same file on every call wastes bandwidth and
        adds latency before each subscribe.
        """
        mock = _make_mock_fal()
        _run_module(mock)

        self.assertEqual(
            mock.upload_file.call_count, 1,
            f"upload_file was called {mock.upload_file.call_count}x — "
            "expected exactly 1. Duplicate uploads add cost with no benefit.",
        )

    # ── Subscribe call count ──────────────────────────────────────────────────

    def test_exactly_three_subscribe_calls(self):
        """
        The full pipeline requires exactly 3 endpoint calls:
          1. fal-ai/sam-3/3d-body
          2. fal-ai/sam-3/3d-objects
          3. fal-ai/sam-3/3d-align
        Any additional call is an unnecessary $0.02 charge.
        """
        mock = _make_mock_fal()
        _run_module(mock)

        self.assertEqual(
            mock.subscribe.call_count, 3,
            f"subscribe was called {mock.subscribe.call_count}x — "
            "expected exactly 3 (3d-body + 3d-objects + 3d-align).",
        )

    # ── Correct endpoints in correct order ────────────────────────────────────

    def test_endpoints_called_in_correct_order(self):
        """
        3d-align depends on outputs from 3d-body and 3d-objects, so those
        two must complete first. Wrong order → runtime error or garbage output,
        which would force a costly retry.
        """
        mock = _make_mock_fal()
        _run_module(mock)

        calls     = mock.subscribe.call_args_list
        endpoints = [c[0][0] for c in calls]

        self.assertEqual(endpoints[0], "fal-ai/sam-3/3d-body",
                         "Call 1 must be fal-ai/sam-3/3d-body")
        self.assertEqual(endpoints[1], "fal-ai/sam-3/3d-objects",
                         "Call 2 must be fal-ai/sam-3/3d-objects")
        self.assertEqual(endpoints[2], "fal-ai/sam-3/3d-align",
                         "Call 3 must be fal-ai/sam-3/3d-align")

    # ── Same uploaded URL reused across all subscribe calls ───────────────────

    def test_uploaded_url_reused_not_reuploaded(self):
        """
        All 3 subscribe calls must use the URL returned by upload_file.
        If any call silently re-uploads the file, that's a hidden extra cost.
        """
        mock = _make_mock_fal()
        _run_module(mock)

        for idx, c in enumerate(mock.subscribe.call_args_list):
            args = c[1].get("arguments", {})
            self.assertEqual(
                args.get("image_url"), UPLOADED_URL,
                f"subscribe call #{idx + 1} ({c[0][0]}) used "
                f"image_url='{args.get('image_url')}' instead of the "
                f"pre-uploaded '{UPLOADED_URL}'.",
            )

    # ── Equipment prompt is never "person" ───────────────────────────────────

    def test_objects_prompt_is_not_person(self):
        """
        3d-objects must NOT use prompt="person" — that reconstructs the wrong
        mesh (person instead of equipment), wasting $0.02 and corrupting the
        alignment step so the trainer won't line up with real equipment in VR.
        """
        mock = _make_mock_fal()
        _run_module(mock)

        objects_args = mock.subscribe.call_args_list[1][1]["arguments"]
        self.assertNotEqual(
            objects_args.get("prompt"), "person",
            "3d-objects prompt must describe the gym equipment, not 'person'. "
            "Using 'person' reconstructs the wrong mesh and breaks VR alignment.",
        )

    def test_objects_prompt_describes_equipment(self):
        """
        3d-objects prompt must be a non-empty string describing equipment.
        An empty or missing prompt gives the API no target to reconstruct.
        """
        mock = _make_mock_fal()
        _run_module(mock)

        objects_args = mock.subscribe.call_args_list[1][1]["arguments"]
        prompt = objects_args.get("prompt", "")
        self.assertTrue(
            isinstance(prompt, str) and len(prompt) > 0,
            "3d-objects must have a non-empty equipment prompt.",
        )

    def test_custom_equipment_prompt_is_forwarded(self):
        """
        When the caller passes a specific equipment name (e.g. 'barbell'),
        it must reach 3d-objects unchanged — not overridden by a hardcoded value.
        """
        mock = _make_mock_fal()
        sys.modules["fal_client"] = mock
        sys.modules.pop("module_3d", None)

        spec = importlib.util.spec_from_file_location("module_3d", MODULE_PATH)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Reset call count from module-level execution, then call directly
        mock.subscribe.reset_mock()
        mock.subscribe.side_effect = [
            {"model_glb": {"url": BODY_URL},
             "metadata": {"people": [{"focal_length": FOCAL_LEN}]}},
            {"model_glb": {"url": OBJECT_URL}},
            {"scene_glb": {"url": SCENE_URL}},
        ]

        mod.create_3d_scene(UPLOADED_URL, equipment_prompt="barbell")

        objects_args = mock.subscribe.call_args_list[1][1]["arguments"]
        self.assertEqual(
            objects_args.get("prompt"), "barbell",
            "Custom equipment_prompt 'barbell' was not forwarded to 3d-objects.",
        )

    # ── Correct data flow (outputs reused, not re-fetched) ────────────────────

    def test_body_mesh_url_passed_to_align(self):
        """
        3d-align must receive body_mesh_url directly from the 3d-body result.
        Fetching it again via a separate call would be an extra charge.
        """
        mock = _make_mock_fal()
        _run_module(mock)

        align_args = mock.subscribe.call_args_list[2][1]["arguments"]
        self.assertEqual(
            align_args.get("body_mesh_url"), BODY_URL,
            "body_mesh_url must come from the cached 3d-body result.",
        )

    def test_object_mesh_url_passed_to_align(self):
        """
        3d-align must receive object_mesh_url directly from the 3d-objects result.
        """
        mock = _make_mock_fal()
        _run_module(mock)

        align_args = mock.subscribe.call_args_list[2][1]["arguments"]
        self.assertEqual(
            align_args.get("object_mesh_url"), OBJECT_URL,
            "object_mesh_url must come from the cached 3d-objects result.",
        )

    def test_focal_length_from_body_passed_to_align(self):
        """
        focal_length for 3d-align must come from 3d-body's metadata,
        not from an additional API call.
        """
        mock = _make_mock_fal()
        _run_module(mock)

        align_args = mock.subscribe.call_args_list[2][1]["arguments"]
        self.assertEqual(
            align_args.get("focal_length"), FOCAL_LEN,
            "focal_length must be extracted from 3d-body metadata, "
            "not fetched via a separate call.",
        )

    # ── Error short-circuit (no wasted calls after failure) ───────────────────

    def test_no_calls_after_body_failure(self):
        """
        If 3d-body fails (e.g. no person detected), 3d-objects and 3d-align
        must NOT be called — their inputs don't exist yet.
        Calling them anyway would waste $0.04.
        """
        mock = _make_mock_fal(
            subscribe_side_effect=Exception("422: Segmentation failed")
        )
        try:
            _run_module(mock)
        except Exception:
            pass

        self.assertEqual(
            mock.subscribe.call_count, 1,
            f"After 3d-body fails, subscribe was called "
            f"{mock.subscribe.call_count}x — expected exactly 1.",
        )

    def test_no_align_call_after_objects_failure(self):
        """
        If 3d-objects fails, 3d-align must NOT be called (no object mesh).
        Calling it anyway would waste $0.02 and produce wrong output.
        """
        mock = _make_mock_fal(
            subscribe_side_effect=[
                {"model_glb": {"url": BODY_URL},
                 "metadata": {"people": [{"focal_length": FOCAL_LEN}]}},
                Exception("422: No objects reconstructed"),
            ]
        )
        try:
            _run_module(mock)
        except Exception:
            pass

        self.assertEqual(
            mock.subscribe.call_count, 2,
            f"After 3d-objects fails, subscribe was called "
            f"{mock.subscribe.call_count}x — expected exactly 2.",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
