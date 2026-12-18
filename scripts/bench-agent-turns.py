#!/usr/bin/env python3
"""
bench-agent-turns.py — how much prompt is read again in agent-style conversations?

Four deterministic scenarios, each with its own system prompt (so no scenario reuses another's
cache). Requests go over SSH to /api/chat, greedy, thinking off, short answers, so the numbers
measure prompt handling, not generation.

  S1 append       8 turns; every turn appends the real answer and a new user message
  S2 edit-last    the S1 history after turn 8, then the last user message replaced 3 times
  S3 branch       the S1 history after turn 4, then 3 different next messages from that point
  S4 interleave   two conversations, turns alternating on the same server

Per request the script keeps prompt_eval_count, wall time and the characters sent. Note that
Ollama's prompt_eval_count is the length of the WHOLE prompt, cached part included, so it does not
show what was read again. What the server really computed is in the llama-server log ("prompt eval
time = ... / N tokens", new tokens only). Pass --container NAME to read it from that container's log
on the host after the run; `attach` adds it to a result file afterwards. Then
reread_ratio = sum(new tokens read) / sum(prompt_eval_count) (0.1 = a tenth of all prompt text was
computed). Without the log the ratio is not reported; wall time stays comparable between settings.

  run <ssh-host> <port> <model> <out.json> [tag] [--system-tokens N] [--turn-tokens N] [--container NAME] [--seed N]
  attach <result.json> <ssh-host> <container-name | /remote/log/file>
"""
import json
import random
import statistics
import re
import subprocess
import sys
import time
from pathlib import Path

SSH_KEY = Path.home() / ".ssh" / "claude"
CHARS_PER_TOKEN = 4
VOCAB = ["alpha", "beta", "gamma", "delta", "robot", "server", "kernel", "memory", "stream", "token",
         "cache", "layer", "agent", "tool", "result", "file", "plan", "check", "build", "test"]
ANSWER_TOKENS = 64


def words(rnd, tokens):
    n = max(1, int(tokens * CHARS_PER_TOKEN / 6))   # about 6 characters per word incl. space
    return " ".join(rnd.choice(VOCAB) for _ in range(n))


def read_stream(lines, started):
    """Client TTFT includes SSH and network time. Ignore empty metadata chunks."""
    tokens, first, final = [], None, None
    for line in lines:
        if not line.strip():
            continue
        chunk = json.loads(line)
        if "error" in chunk:
            raise RuntimeError(chunk["error"])
        content = chunk.get("message", {}).get("content", "")
        if content:
            if first is None:
                first = time.monotonic() - started
            tokens.append(content)
        if chunk.get("done"):
            final = chunk
    if final is None:
        raise RuntimeError("chat stream ended before done")
    rec = {k: final.get(k, 0) for k in ("prompt_eval_count", "eval_count", "prompt_eval_duration",
                                        "eval_duration", "load_duration")}
    rec["ttft_s"] = first
    rec["wall_s"] = time.monotonic() - started
    rec["decode_tps"] = rec["eval_count"] * 1e9 / rec["eval_duration"] if rec["eval_duration"] else None
    return "".join(tokens), rec


def chat(host, port, model, messages):
    body = json.dumps({"model": model, "stream": True, "think": False, "messages": messages,
                       "options": {"temperature": 0, "seed": 1, "num_predict": ANSWER_TOKENS}})
    cmd = ["ssh", "-i", str(SSH_KEY), f"philipp@{host}",
           f"curl -sS -N -m 1800 localhost:{int(port)}/api/chat -d @-"]
    started = time.monotonic()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8") as proc:
        try:
            proc.stdin.write(body)
            proc.stdin.close()
            answer, rec = read_stream(proc.stdout, started)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        except BaseException:
            proc.kill()
            raise
    rec["chars"] = sum(len(m["content"]) for m in messages)
    return answer, rec


class Conversation:
    """One conversation: a system prompt plus alternating user and assistant messages."""

    def __init__(self, seed, system_tokens, turn_tokens):
        self.rnd = random.Random(seed)
        self.turn_tokens = turn_tokens
        self.messages = [{"role": "system", "content": words(self.rnd, system_tokens)}]

    def user_text(self):
        return words(self.rnd, self.turn_tokens)

    def snapshot(self):
        return list(self.messages)


def turn(host, port, model, conv, user_msg, log, label, keep=True):
    msgs = conv.snapshot() + [{"role": "user", "content": user_msg}]
    answer, rec = chat(host, port, model, msgs)
    rec["label"] = label
    log.append(rec)
    if keep:
        conv.messages = msgs + [{"role": "assistant", "content": answer}]
    return answer


def scenario_append(host, port, model, s, log, sys_tok, turn_tok):
    conv = Conversation(seed=101 + s, system_tokens=sys_tok, turn_tokens=turn_tok)
    for i in range(1, 9):
        turn(host, port, model, conv, conv.user_text(), log, f"append-{i}")


def scenario_edit_last(host, port, model, s, log, sys_tok, turn_tok):
    conv = Conversation(seed=201 + s, system_tokens=sys_tok, turn_tokens=turn_tok)
    for i in range(1, 9):
        turn(host, port, model, conv, conv.user_text(), log, f"edit-prefix-{i}")
    base = conv.snapshot()[:-2]  # remove the last user/assistant pair
    for k in range(3):
        conv.messages = base
        turn(host, port, model, conv, conv.user_text(), log, f"edit-last-{k + 1}", keep=False)


def scenario_branch(host, port, model, s, log, sys_tok, turn_tok):
    conv = Conversation(seed=301 + s, system_tokens=sys_tok, turn_tokens=turn_tok)
    for i in range(1, 5):
        turn(host, port, model, conv, conv.user_text(), log, f"branch-prefix-{i}")
    base = conv.snapshot()
    for k in range(3):
        conv.messages = base
        turn(host, port, model, conv, conv.user_text(), log, f"branch-{k + 1}", keep=False)


def scenario_interleave(host, port, model, s, log, sys_tok, turn_tok):
    a = Conversation(seed=401 + s, system_tokens=sys_tok, turn_tokens=turn_tok)
    b = Conversation(seed=501 + s, system_tokens=sys_tok, turn_tokens=turn_tok)
    for i in range(1, 5):
        turn(host, port, model, a, a.user_text(), log, f"interleave-a-{i}")
        turn(host, port, model, b, b.user_text(), log, f"interleave-b-{i}")


SCENARIOS = [("S1-append", scenario_append), ("S2-edit-last", scenario_edit_last),
             ("S3-branch", scenario_branch), ("S4-interleave", scenario_interleave)]


def summarise(log):
    total_prompt = sum(r["prompt_eval_count"] for r in log)
    summary = {"requests": len(log), "prompt_tokens_total": total_prompt,
               "wall_s": round(sum(r["wall_s"] for r in log), 2)}
    for metric in ("ttft_s", "decode_tps"):
        vals = [r[metric] for r in log if r.get(metric) is not None]
        if vals:
            summary["median_" + metric] = statistics.median(vals)
    if log and all("new_tokens" in r for r in log):
        new = sum(r["new_tokens"] for r in log)
        summary["new_tokens_read"] = new
        summary["reread_ratio"] = round(new / total_prompt, 4) if total_prompt else None
    return summary


def new_tokens_from_log(host, source, n):
    """The last n 'prompt eval time ... / N tokens' counts of a container log (or remote log file), in order."""
    if source.startswith("/"):
        cmd = f"grep 'prompt eval time' {source}"
    else:
        cmd = f"docker logs {source} 2>&1 | grep 'prompt eval time'"
    out = subprocess.run(["ssh", "-i", str(SSH_KEY), f"philipp@{host}", cmd],
                         capture_output=True, text=True).stdout
    nums = [int(m.group(1)) for line in out.splitlines() if (m := re.search(r"/\s+(\d+) tokens", line))]
    return nums[-n:] if len(nums) >= n else None


def attach_new_tokens(result, counts):
    """Add the server's new-token counts to a result, scenario by scenario, in request order."""
    i = 0
    for sc in result["scenarios"].values():
        for rec in sc["requests"]:
            rec["new_tokens"] = counts[i]
            i += 1
        sc["summary"] = summarise(sc["requests"])


def run(host, port, model, out, tag="", system_tokens=1000, turn_tokens=300, container=None, seed=0):
    result = {"seed": seed, "tag": tag, "model": model, "system_tokens": system_tokens, "turn_tokens": turn_tokens,
              "scenarios": {}}
    for s, (name, fn) in enumerate(SCENARIOS):
        log = []
        fn(host, port, model, s + 1000 * seed, log, system_tokens, turn_tokens)
        result["scenarios"][name] = {"summary": summarise(log), "requests": log}
    if container:
        total = sum(len(sc["requests"]) for sc in result["scenarios"].values())
        counts = new_tokens_from_log(host, container, total)
        if counts:
            attach_new_tokens(result, counts)
        else:
            print(f"warning: found fewer than {total} 'prompt eval time' lines in the log of {container}")
    for name, sc in result["scenarios"].items():
        print(f"{name}: {sc['summary']}")
    Path(out).write_text(json.dumps(result, indent=1))


def attach(path, host, source):
    result = json.loads(Path(path).read_text())
    total = sum(len(sc["requests"]) for sc in result["scenarios"].values())
    counts = new_tokens_from_log(host, source, total)
    if not counts:
        sys.exit(f"fewer than {total} 'prompt eval time' lines in {source}")
    attach_new_tokens(result, counts)
    Path(path).write_text(json.dumps(result, indent=1))
    for name, sc in result["scenarios"].items():
        print(f"{name}: {sc['summary']}")


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {"--system-tokens": 1000, "--turn-tokens": 300, "--container": None, "--seed": 0}
    for flag in list(opts):
        if flag in args:
            i = args.index(flag)
            opts[flag] = args[i + 1] if flag == "--container" else int(args[i + 1])
            del args[i:i + 2]
    if len(args) >= 5 and args[0] == "run":
        run(*args[1:5], *(args[5:6]), system_tokens=opts["--system-tokens"], turn_tokens=opts["--turn-tokens"],
            container=opts["--container"], seed=opts["--seed"])
    elif len(args) == 4 and args[0] == "attach":
        attach(*args[1:4])
    else:
        print(__doc__)
        sys.exit(2)
