"""Provider-policy tests use mocked HTTP and never consume inference credits."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'basestation'))
import llm
from brain import Brain
from perception import Perception
from PIL import Image


class OpenRouterPolicyTests(unittest.TestCase):
    def response(self, data):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(data).encode()
        return response

    def test_fixed_provider_and_model_ignore_legacy_environment(self):
        with patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test-key',
                                     'EQ_LLM_BASE': 'https://other.invalid',
                                     'EQ_VISION_MODEL': 'another-model'}), \
                patch('urllib.request.urlopen', return_value=self.response(
                    {'choices': [{'message': {'content': '{"ok":true}'}}]})) as transport:
            text, latency, model = llm.chat([{'role': 'user', 'content': 'JSON please'}])
        request = transport.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, 'https://openrouter.ai/api/v1/chat/completions')
        self.assertEqual(body['model'], 'deepseek/deepseek-v4.1-flash')
        self.assertNotIn('models', body)
        self.assertFalse(body['stream'])
        self.assertFalse(any('opencode' in key.lower() for key, _ in request.header_items()))
        self.assertEqual((text, model), ('{"ok":true}', llm.MODEL))
        self.assertGreaterEqual(latency, 0)
        self.assertEqual(transport.call_count, 1)

    def test_other_model_is_rejected_before_network_access(self):
        with patch('urllib.request.urlopen') as transport:
            with self.assertRaisesRegex(ValueError, 'Only'):
                llm.chat([], model='space-bunny-free')
        transport.assert_not_called()

    def test_missing_key_never_reads_cli_credentials(self):
        with patch.dict('os.environ', {}, clear=True), \
                patch('builtins.open', side_effect=AssertionError('Credential file accessed')), \
                patch('urllib.request.urlopen') as transport:
            with self.assertRaisesRegex(RuntimeError, 'OPENROUTER_API_KEY'):
                llm.chat([])
        transport.assert_not_called()

    def test_http_failure_never_switches_model_or_retries(self):
        failure = urllib.error.HTTPError('https://openrouter.ai/api/v1/chat/completions',
                                         429, 'rate limit', {}, io.BytesIO(b'{}'))
        with patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test-key'}), \
                patch('urllib.request.urlopen', side_effect=failure) as transport:
            with self.assertRaisesRegex(RuntimeError, 'HTTP 429'):
                llm.chat([])
        self.assertEqual(transport.call_count, 1)
        failure.close()

    def test_empty_response_is_rejected(self):
        with patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test-key'}), \
                patch('urllib.request.urlopen', return_value=self.response(
                    {'choices': [{'message': {'content': ''}}]})) as transport:
            with self.assertRaisesRegex(RuntimeError, 'no usable text'):
                llm.chat([])
        self.assertEqual(transport.call_count, 1)

    def test_public_configuration_does_not_expose_secret(self):
        with patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test-secret'}):
            public = llm.configuration()
        self.assertTrue(public['configured'])
        self.assertNotIn('test-secret', json.dumps(public))
        self.assertEqual(public['provider'], 'OpenRouter')

    def test_perception_is_local_and_never_calls_the_api(self):
        results = []
        detector = MagicMock()
        detector.analyze.return_value = dict(visibility='usable', defects=[], scene='No crack-like region.', latency=0.01,
                                             model='fixture', heatmap=None)
        perception = Perception(lambda rid, data: results.append(data), detector=detector)
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / 'frame.png'
            Image.new('RGB', (2, 2)).save(filename)
            with patch('llm.chat') as chat, patch('urllib.request.urlopen') as transport:
                perception._run('R1', filename, {})
        perception.pool.shutdown()
        self.assertEqual(chat.call_count, 0)
        self.assertEqual(transport.call_count, 0)
        self.assertTrue(results[0]['ok'])

    def test_perception_model_failure_is_reported_not_raised(self):
        results = []
        detector = MagicMock()
        detector.analyze.side_effect = RuntimeError('CUDA out of memory')
        perception = Perception(lambda rid, data: results.append(data), detector=detector)
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / 'frame.png'
            Image.new('RGB', (2, 2)).save(filename)
            perception._run('R1', filename, {})
        perception.pool.shutdown()
        self.assertFalse(results[0]['ok'])
        self.assertFalse(perception.busy[('R1', 'frame')])

    def test_coordinator_parse_failure_uses_no_other_model(self):
        station = MagicMock()
        brain = Brain(station)
        state = dict(sectors=[], robots=[], findings=[], inspection=dict(area=dict(wall=0, ceiling=0)))
        with patch('llm.chat', return_value=('not JSON', 0.1, llm.MODEL)) as chat, \
                patch('llm.configuration', return_value=dict(configured=True)):
            brain._run(state, 'test', None)
        brain.pool.shutdown()
        self.assertEqual(chat.call_count, 1)
        self.assertFalse(station.post_async.call_args.args[1]['ok'])


if __name__ == '__main__':
    unittest.main()
