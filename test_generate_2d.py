"""
Tests for generate_2d.py — verifies minimum necessary Gemini API calls.

Each Gemini image generation call has a cost. This suite ensures:
  - Exactly 1 API call per image (no retries hidden in the pipeline)
  - The equipment image is read once and sent in full (not re-read per call)
  - The trainer prompt is included and unchanged
  - Both IMAGE and TEXT response modalities are requested (required for image output)
  - Errors surface cleanly without triggering additional calls
"""

import os
import sys
import base64
import unittest
from unittest.mock import MagicMock, patch, mock_open

# ── Fake image bytes used across tests ───────────────────────────────────────

FAKE_IMAGE_BYTES   = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8   # minimal PNG header
FAKE_OUTPUT_BYTES  = b"\x89PNG\r\n\x1a\n" + b"\x01" * 8
FAKE_OUTPUT_B64    = base64.b64encode(FAKE_OUTPUT_BYTES)    # Gemini returns base64

EQUIPMENT_PATH = "test.png"
OUTPUT_PATH    = "trainer_2d.png"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_mock_response(image_data=None, include_image=True):
    """Build a mock Gemini response with an inline image part."""
    part = MagicMock()
    if include_image:
        part.inline_data      = MagicMock()
        part.inline_data.data = image_data if image_data is not None else FAKE_OUTPUT_B64
    else:
        part.inline_data = None

    candidate = MagicMock()
    candidate.content.parts = [part]

    response = MagicMock()
    response.candidates = [candidate]
    return response


def _make_mock_client(response=None):
    """Build a mock google.genai.Client."""
    mock_client       = MagicMock()
    mock_client.models.generate_content.return_value = (
        response if response is not None else _make_mock_response()
    )
    return mock_client


# ── Test Suite ────────────────────────────────────────────────────────────────

class TestGenerateTrainerImage(unittest.TestCase):

    # ── Exactly one API call ──────────────────────────────────────────────────

    def test_exactly_one_generate_content_call(self):
        """
        One equipment image must produce exactly one Gemini API call.
        Hidden retries or duplicated calls would inflate cost silently.
        """
        mock_client = _make_mock_client()

        with patch("generate_2d.genai.Client", return_value=mock_client), \
             patch("os.path.exists", return_value=True), \
             patch("os.environ.get", return_value="fake-api-key"), \
             patch("builtins.open", mock_open(read_data=FAKE_IMAGE_BYTES)), \
             patch("generate_2d.open", mock_open(read_data=FAKE_IMAGE_BYTES)):

            import generate_2d
            generate_2d.generate_trainer_image(EQUIPMENT_PATH, OUTPUT_PATH)

        self.assertEqual(
            mock_client.models.generate_content.call_count, 1,
            f"generate_content was called {mock_client.models.generate_content.call_count}x "
            "— expected exactly 1.",
        )

    # ── Correct model ─────────────────────────────────────────────────────────

    def test_image_generation_model_is_used(self):
        """
        Must use a model that supports image output.
        Using a text-only model would return no image and waste the call.
        """
        mock_client = _make_mock_client()

        with patch("generate_2d.genai.Client", return_value=mock_client), \
             patch("os.path.exists", return_value=True), \
             patch("os.environ.get", return_value="fake-api-key"), \
             patch("builtins.open", mock_open(read_data=FAKE_IMAGE_BYTES)), \
             patch("generate_2d.open", mock_open(read_data=FAKE_IMAGE_BYTES)):

            import generate_2d
            generate_2d.generate_trainer_image(EQUIPMENT_PATH, OUTPUT_PATH)

        call_kwargs = mock_client.models.generate_content.call_args[1]
        model = call_kwargs.get("model", "")
        self.assertIn(
            "image", model,
            f"Model '{model}' does not appear to support image generation. "
            "Use gemini-2.0-flash-exp-image-generation or equivalent.",
        )

    # ── IMAGE modality is requested ───────────────────────────────────────────

    def test_image_modality_is_requested(self):
        """
        response_modalities must include 'IMAGE', otherwise Gemini won't
        return an image even if the model supports it — wasting the call.
        """
        mock_client = _make_mock_client()

        with patch("generate_2d.genai.Client", return_value=mock_client), \
             patch("os.path.exists", return_value=True), \
             patch("os.environ.get", return_value="fake-api-key"), \
             patch("builtins.open", mock_open(read_data=FAKE_IMAGE_BYTES)), \
             patch("generate_2d.open", mock_open(read_data=FAKE_IMAGE_BYTES)):

            import generate_2d
            generate_2d.generate_trainer_image(EQUIPMENT_PATH, OUTPUT_PATH)

        call_kwargs = mock_client.models.generate_content.call_args[1]
        config      = call_kwargs.get("config")
        modalities  = getattr(config, "response_modalities", None) or []
        self.assertIn(
            "IMAGE", modalities,
            "response_modalities must include 'IMAGE' or Gemini won't return an image.",
        )

    # ── Trainer prompt is present ─────────────────────────────────────────────

    def test_trainer_prompt_is_sent(self):
        """
        The trainer prompt must be included in the API call.
        An empty or missing prompt produces a generic (unusable) image.
        """
        mock_client = _make_mock_client()

        with patch("generate_2d.genai.Client", return_value=mock_client), \
             patch("os.path.exists", return_value=True), \
             patch("os.environ.get", return_value="fake-api-key"), \
             patch("builtins.open", mock_open(read_data=FAKE_IMAGE_BYTES)), \
             patch("generate_2d.open", mock_open(read_data=FAKE_IMAGE_BYTES)):

            import generate_2d
            generate_2d.generate_trainer_image(EQUIPMENT_PATH, OUTPUT_PATH)

        call_kwargs = mock_client.models.generate_content.call_args[1]
        contents    = call_kwargs.get("contents", [])

        full_text = ""
        for content in contents:
            for part in getattr(content, "parts", []):
                text = getattr(part, "text", None)
                if text:
                    full_text += text

        self.assertGreater(len(full_text), 50,
                           "Trainer prompt appears to be missing or too short in the API call.")

    # ── Equipment image bytes are sent ────────────────────────────────────────

    def test_equipment_image_bytes_are_sent(self):
        """
        The equipment image must be sent as inline bytes in the API call —
        not re-read multiple times or passed as a stale reference.
        Wraps the real Part.from_bytes so Pydantic validation still passes
        while we capture what was actually passed.
        """
        from google.genai import types as real_types

        mock_client  = _make_mock_client()
        captured     = []
        real_fn      = real_types.Part.from_bytes

        def capturing_from_bytes(**kw):
            captured.append(kw)
            return real_fn(**kw)

        with patch("generate_2d.genai.Client", return_value=mock_client), \
             patch("os.path.exists", return_value=True), \
             patch("os.environ.get", return_value="fake-api-key"), \
             patch("generate_2d.types.Part.from_bytes", side_effect=capturing_from_bytes), \
             patch("builtins.open", mock_open(read_data=FAKE_IMAGE_BYTES)), \
             patch("generate_2d.open", mock_open(read_data=FAKE_IMAGE_BYTES)):

            import generate_2d
            generate_2d.generate_trainer_image(EQUIPMENT_PATH, OUTPUT_PATH)

        self.assertEqual(len(captured), 1,
                         "from_bytes must be called exactly once — one image sent per call.")
        self.assertEqual(captured[0]["data"], FAKE_IMAGE_BYTES,
                         "Image bytes sent to Gemini don't match the file contents.")

    # ── Error: missing file — no API call made ────────────────────────────────

    def test_no_api_call_if_file_missing(self):
        """
        If the equipment image doesn't exist, the function must raise
        FileNotFoundError immediately — no API call should be made.
        Calling the API without a valid image wastes money and returns garbage.
        """
        mock_client = _make_mock_client()

        with patch("generate_2d.genai.Client", return_value=mock_client), \
             patch("os.environ.get", return_value="fake-api-key"):

            import generate_2d
            with self.assertRaises(FileNotFoundError):
                generate_2d.generate_trainer_image("nonexistent.png", OUTPUT_PATH)

        self.assertEqual(
            mock_client.models.generate_content.call_count, 0,
            "API must not be called when the input image is missing.",
        )

    # ── Error: missing API key — no API call made ─────────────────────────────

    def test_no_api_call_if_key_missing(self):
        """
        If GEMINI_API_KEY is not set, raise EnvironmentError before calling
        the API — avoids an auth-failed roundtrip that still counts as a call.
        """
        mock_client = _make_mock_client()

        with patch("generate_2d.genai.Client", return_value=mock_client), \
             patch("os.path.exists", return_value=True), \
             patch("os.environ.get", return_value=None):

            import generate_2d
            with self.assertRaises(EnvironmentError):
                generate_2d.generate_trainer_image(EQUIPMENT_PATH, OUTPUT_PATH)

        self.assertEqual(
            mock_client.models.generate_content.call_count, 0,
            "API must not be called when GEMINI_API_KEY is missing.",
        )

    # ── Error: Gemini returns no image ────────────────────────────────────────

    def test_runtime_error_if_no_image_in_response(self):
        """
        If Gemini responds with text only (no image part), the function must
        raise RuntimeError instead of silently saving an empty file.
        """
        mock_client = _make_mock_client(response=_make_mock_response(include_image=False))

        with patch("generate_2d.genai.Client", return_value=mock_client), \
             patch("os.path.exists", return_value=True), \
             patch("os.environ.get", return_value="fake-api-key"), \
             patch("builtins.open", mock_open(read_data=FAKE_IMAGE_BYTES)), \
             patch("generate_2d.open", mock_open(read_data=FAKE_IMAGE_BYTES)):

            import generate_2d
            with self.assertRaises(RuntimeError):
                generate_2d.generate_trainer_image(EQUIPMENT_PATH, OUTPUT_PATH)


if __name__ == "__main__":
    unittest.main(verbosity=2)
