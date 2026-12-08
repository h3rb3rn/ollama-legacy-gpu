import importlib.util
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), SCRIPTS / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


turns = load('bench-agent-turns')
conc = load('bench-concurrency')


class AgentTurnsHelpers(unittest.TestCase):
    def test_summary_without_server_log_has_no_reread_ratio(self):
        log = [{"prompt_eval_count": 100, "chars": 400, "wall_s": 1.0, "eval_count": 5},
               {"prompt_eval_count": 200, "chars": 800, "wall_s": 0.5, "eval_count": 5}]
        s = turns.summarise(log)
        self.assertEqual(s["requests"], 2)
        self.assertEqual(s["prompt_tokens_total"], 300)
        self.assertNotIn("reread_ratio", s)

    def test_summary_with_new_tokens_gives_reread_ratio(self):
        log = [{"prompt_eval_count": 1000, "new_tokens": 1000, "wall_s": 1.0},
               {"prompt_eval_count": 1500, "new_tokens": 500, "wall_s": 0.5}]
        s = turns.summarise(log)
        self.assertEqual(s["new_tokens_read"], 1500)
        self.assertAlmostEqual(s["reread_ratio"], 0.6)

    def test_attach_new_tokens_follows_request_order(self):
        result = {"scenarios": {
            "S1": {"requests": [{"prompt_eval_count": 10, "wall_s": 1}, {"prompt_eval_count": 20, "wall_s": 1}]},
            "S2": {"requests": [{"prompt_eval_count": 30, "wall_s": 1}]}}}
        turns.attach_new_tokens(result, [10, 5, 7])
        self.assertEqual([r["new_tokens"] for r in result["scenarios"]["S1"]["requests"]], [10, 5])
        self.assertEqual(result["scenarios"]["S2"]["requests"][0]["new_tokens"], 7)
        self.assertEqual(result["scenarios"]["S1"]["summary"]["new_tokens_read"], 15)

    def test_conversation_is_deterministic(self):
        a = turns.Conversation(seed=1, system_tokens=50, turn_tokens=20)
        b = turns.Conversation(seed=1, system_tokens=50, turn_tokens=20)
        self.assertEqual(a.messages, b.messages)
        self.assertEqual(a.user_text(), b.user_text())

    def test_system_prompt_size_follows_tokens(self):
        conv = turns.Conversation(seed=2, system_tokens=400, turn_tokens=20)
        self.assertGreater(len(conv.messages[0]["content"]), 400)


class ConcurrencyHelpers(unittest.TestCase):
    def test_percentiles(self):
        vals = [1, 2, 3, 4, 5]
        self.assertEqual(conc.percentile(vals, 0.5), 3)
        self.assertEqual(conc.percentile(vals, 0.95), 5)
        self.assertIsNone(conc.percentile([], 0.5))

    def test_conversation_words_deterministic(self):
        self.assertEqual(conc.conversation_words(3, 10), conc.conversation_words(3, 10))


if __name__ == '__main__':
    unittest.main()
