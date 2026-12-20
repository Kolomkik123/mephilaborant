"""Offline request routing checks. No external API or real keys needed."""
import json
import os
import unittest
from unittest.mock import patch

import httpx

from app.llm.provider import LLMError, OpenAICompatibleProvider


class GroqVisionTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.status = 200

        def respond(request):
            self.requests.append(request)
            if self.status != 200:
                return httpx.Response(self.status, json={"error": {"message": "private text"}})
            return httpx.Response(200, json={"choices": [{
                "message": {"role": "assistant", "content": "{}"},
                "index": 0, "finish_reason": "stop",
            }]})

        def client(**kwargs):
            instance = httpx.Client(transport=httpx.MockTransport(respond))
            self.addCleanup(instance.close)
            return instance

        mock_client = patch("openai._base_client.SyncHttpxClientWrapper", side_effect=client)
        mock_client.start()
        self.addCleanup(mock_client.stop)
        self.provider = OpenAICompatibleProvider(
            base_url="https://openrouter.ai/api/v1", api_key="router-test",
            model="openrouter/free", vision_model="groq/qwen/qwen3.8-27b", name="openrouter",
        )
        self.prompt = [{"role": "user", "content": "Read the table as JSON."}]

    @patch.dict(os.environ, GROQ_API_KEY="groq-test")
    def test_only_images_use_groq(self):
        self.provider.chat(self.prompt)
        self.provider.chat(self.prompt, images=[b"sample"], json_out=True)
        text, photo = self.requests
        self.assertEqual(text.url.host, "openrouter.ai")
        self.assertEqual(text.headers["authorization"], "Bearer router-test")
        self.assertEqual(str(photo.url), "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(photo.headers["authorization"], "Bearer groq-test")
        body = json.loads(photo.content)
        self.assertEqual(body["model"], "qwen/qwen3.8-27b")
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["messages"][-1]["content"][-1]["type"], "image_url")

    @patch.dict(os.environ, GROQ_API_KEY="")
    def test_missing_key_does_not_forward_photo(self):
        with self.assertRaisesRegex(LLMError, "GROQ_API_KEY"):
            self.provider.chat(self.prompt, images=[b"sample"])
        self.assertEqual(self.requests, [])

    @patch.dict(os.environ, GROQ_API_KEY="groq-test")
    def test_no_raw_error_or_forwarding(self):
        self.status = 401
        with self.assertRaisesRegex(LLMError, "401") as cm:
            self.provider.chat(self.prompt, images=[b"sample"])
        self.assertNotIn("private text", str(cm.exception))
        self.assertEqual(len(self.requests), 1)

    def test_original_openrouter_vision_still_works(self):
        self.provider.vision_model = "openrouter/free"
        self.provider.chat(self.prompt, images=[b"sample"])
        self.assertEqual(self.requests[0].url.host, "openrouter.ai")
