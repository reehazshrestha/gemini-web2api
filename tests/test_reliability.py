"""Regression coverage for real Gemini framing and Vercel request handling."""
import asyncio
import json
import threading
import importlib
import tomllib
from pathlib import Path
import unittest
from unittest import mock

import httpx

from gemini_web2api import gemini
from gemini_web2api.config import CONFIG, load_runtime_config
from api.index import app


def frame(text, alternative=None):
    candidates = [["candidate", [text]]]
    if alternative:
        candidates.append(["other", [alternative]])
    return ["wrb.fr", None, json.dumps([None, None, None, None, candidates])]


class UpstreamTests(unittest.TestCase):
    def setUp(self):
        self.config = mock.patch.dict(CONFIG, retry_attempts=3, retry_delay_sec=0,
                                      log_requests=False, total_timeout_sec=10)
        self.config.start()
        self.sleep = mock.patch.object(gemini.time, "sleep")
        self.sleep.start()

    def tearDown(self):
        self.sleep.stop()
        self.config.stop()

    def run_transport(self, handler, streaming=False):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            with mock.patch.object(gemini, "_get_httpx_client", return_value=client):
                if streaming:
                    return list(gemini.generate_stream("hello", 1, 4))
                return gemini.generate("hello", 1, 4)

    def test_short_reply_and_multiple_envelopes(self):
        raw = json.dumps([["metadata"], frame("OK", "wrong alternative")])
        self.assertEqual(gemini.extract_response_text(raw), "OK")

    def test_latest_shorter_correction_wins(self):
        raw = '\n'.join(json.dumps([frame(t)]) for t in ["Long draft", "Final"])
        self.assertEqual(gemini.extract_response_text(raw), "Final")

    def test_trailing_line_and_utf8(self):
        content = ")]}'\n12\n" + json.dumps([frame("Hi 👋")], ensure_ascii=False)
        self.assertEqual(self.run_transport(lambda r: httpx.Response(200, text=content), True), ["Hi 👋"])

    def test_empty_response_retries(self):
        calls = []
        def handler(request):
            calls.append(request)
            return httpx.Response(200, text="" if len(calls) == 1 else json.dumps([frame("ok")]))
        self.assertEqual(self.run_transport(handler), "ok")
        self.assertEqual(len(calls), 2)

    def test_exhausted_empty_response_is_error(self):
        with self.assertRaises(gemini.EmptyResponseError):
            self.run_transport(lambda r: httpx.Response(200, text="login page"))

    def test_403_not_retried(self):
        handler = mock.Mock(return_value=httpx.Response(403))
        with self.assertRaises(httpx.HTTPStatusError):
            self.run_transport(handler)
        self.assertEqual(handler.call_count, 1)

    def test_429_retried_with_retry_after(self):
        handler = mock.Mock(side_effect=[httpx.Response(429, headers={"Retry-After": "1"}),
                                        httpx.Response(200, text=json.dumps([frame("ok")]))])
        self.assertEqual(self.run_transport(handler), "ok")
        gemini.time.sleep.assert_called_once_with(1)

    def test_partial_stream_never_retried(self):
        calls = []
        def snapshots(*args):
            calls.append(1)
            yield "hello"
            raise httpx.ReadError("disconnected")
        with mock.patch.object(gemini, "_response_snapshots", side_effect=snapshots):
            stream = gemini.generate_stream("hello", 1, 4)
            self.assertEqual(next(stream), "hello")
            with self.assertRaises(httpx.ReadError):
                next(stream)
        self.assertEqual(len(calls), 1)

    def test_revised_stream_is_error(self):
        content = '\n'.join(json.dumps([frame(t)]) for t in ["draft", "final"])
        with self.assertRaisesRegex(RuntimeError, "revised"):
            self.run_transport(lambda r: httpx.Response(200, text=content), True)

    def test_deadline_prevents_request(self):
        with mock.patch.dict(CONFIG, total_timeout_sec=0):
            handler = mock.Mock()
            with self.assertRaises(TimeoutError):
                self.run_transport(handler)
            handler.assert_not_called()

    def test_environment_config_and_cookie(self):
        with mock.patch.dict('os.environ', {"GEMINI_COOKIE": "SID=x;SAPISID=secret", "GEMINI_API_KEYS": "one, two",
                                           "GEMINI_REQUEST_TIMEOUT_SEC": "20"}):
            load_runtime_config()
            self.assertEqual(CONFIG["api_keys"], ["one", "two"])
            self.assertEqual(CONFIG["request_timeout_sec"], 20)
            self.assertEqual(gemini.load_cookie(), ("SID=x;SAPISID=secret", "secret"))


class VercelTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.config = mock.patch.dict(CONFIG, api_keys=[], log_requests=False)
        self.config.start()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.payload = {"messages": [{"role": "user", "content": "hello"}]}

    async def asyncTearDown(self):
        await self.client.aclose()
        self.config.stop()

    async def test_vercel_entrypoint_preserves_public_routes(self):
        root = Path(__file__).resolve().parents[1]
        config = tomllib.loads((root / "pyproject.toml").read_text())
        module, name = config["tool"]["vercel"]["entrypoint"].split(":")
        deployed_app = getattr(importlib.import_module(module), name)
        routing = json.loads((root / "vercel.json").read_text())
        self.assertNotIn("rewrites", routing)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=deployed_app), base_url="http://test"
        ) as client:
            for path in ("/", "/v1/models", "/api/v1/models"):
                response = await client.get(path)
                self.assertEqual(response.status_code, 200, path)
            with mock.patch("api.index.generate", return_value="ok"):
                for path in ("/v1/chat/completions", "/api/v1/chat/completions"):
                    response = await client.post(path, json=self.payload)
                    self.assertEqual(response.status_code, 200, path)

    async def test_invalid_body_returns_400(self):
        for body in [[], None, {"model": None}, {"messages": "hello"}]:
            response = await self.client.post('/v1/chat/completions', content=json.dumps(body))
            self.assertEqual(response.status_code, 400)

    async def test_authentication(self):
        with mock.patch.dict(CONFIG, api_keys=["test-key"]):
            self.assertEqual((await self.client.get('/v1/models')).status_code, 401)
            self.assertEqual((await self.client.get('/v1/models', headers={"Authorization": "Bearer test-key"})).status_code, 200)

    async def test_upload_refs_passed_to_generation(self):
        with mock.patch('api.index.messages_to_prompt', return_value=("describe", [(b'png', 'image/png')])), \
             mock.patch('api.index._upload_images', return_value=['/ref']) as upload, \
             mock.patch('api.index.generate', return_value='answer') as generate:
            response = await self.client.post('/v1/chat/completions', json=self.payload)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(generate.call_args.kwargs['file_refs'], ['/ref'])
            upload.assert_called_once_with([(b'png', 'image/png')])

    async def test_upstream_failure_returns_502(self):
        with mock.patch('api.index.generate', side_effect=RuntimeError('failed')):
            response = await self.client.post('/v1/chat/completions', json=self.payload)
            self.assertEqual(response.status_code, 502)

    async def test_stream_failure_has_error_and_done_without_success(self):
        def fail(*args, **kwargs):
            yield 'partial'
            raise RuntimeError('disconnected')
        with mock.patch('api.index.generate_stream', side_effect=fail):
            response = await self.client.post('/v1/chat/completions', json={**self.payload, 'stream': True})
            self.assertIn('"error"', response.text)
            self.assertNotIn('"finish_reason": "stop"', response.text)
            self.assertTrue(response.text.endswith('data: [DONE]\n\n'))

    async def test_tools_return_structured_calls(self):
        tool = {'type': 'function', 'function': {'name': 'weather', 'parameters': {}}}
        answer = '```tool_call\n{"name":"weather","arguments":{"city":"Paris"}}\n```'
        with mock.patch('api.index.generate', return_value=answer) as generate:
            for stream in (False, True):
                response = await self.client.post('/v1/chat/completions', json={**self.payload, 'tools': [tool], 'stream': stream})
                self.assertEqual(response.status_code, 200)
                self.assertIn('"tool_calls"', response.text)
            self.assertEqual(generate.call_count, 2)

    async def test_slow_generation_does_not_block_health_endpoint(self):
        started, release = threading.Event(), threading.Event()
        def slow(*args, **kwargs):
            started.set()
            release.wait(3)
            return 'ok'
        with mock.patch('api.index.generate', side_effect=slow):
            task = asyncio.create_task(self.client.post('/v1/chat/completions', json=self.payload))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                response = await asyncio.wait_for(self.client.get('/'), timeout=0.5)
                self.assertEqual(response.status_code, 200)
            finally:
                release.set()
                await task


if __name__ == '__main__':
    unittest.main()
