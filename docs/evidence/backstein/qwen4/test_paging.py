"""Run one localhost-only Qwen4 paging trial on backstein."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("binary", type=Path)
parser.add_argument("model", type=Path)
parser.add_argument("mode", choices=["control", "paged", "readahead"])
parser.add_argument("output", type=Path)
args = parser.parse_args()
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
base = f"http://127.0.0.1:{port}"
env = dict(os.environ, LLAMA_QWEN4_PAGED_EXPERTS=str(int(args.mode != "control")),
           GGML_ANDROID_EXPERT_READAHEAD=str(int(args.mode == "readahead")))
cmd = [str(args.binary), "-m", str(args.model), "--host", "127.0.0.1", "--port", str(port),
       "-ngl", "0", "-np", "1", "-t", "2", "-tb", "2", "-c", "512", "-b", "64", "-ub", "64",
       "-lm", "mmap", "-lzm", "on", "--no-repack", "--no-warmup", "-fa", "on",
       "-ctk", "q8_0", "-ctv", "q8_0"]
report = {"mode": args.mode, "cmd": cmd, "runs": []}
def save():
    args.output.write_text(json.dumps(report, indent=2) + "\n")

def faults(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[7]), int(fields[9])

started = time.monotonic()
with args.output.with_suffix(".log").open("x") as log:
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode}")
            if time.monotonic() - started > 300:
                raise TimeoutError("startup exceeded five minutes")
            try:
                with urllib.request.urlopen(base+"/health", timeout=2) as res:
                    if res.status == 200:
                        break
            except OSError:
                time.sleep(0.5)
        report["startup_s"] = time.monotonic() - started
        save()
        for prompt, limit in [("Count from one to eight in English: one,", 8),
                              ("List the months of the year in order. January,", 64)]:
            payload = dict(prompt=prompt, n_predict=limit, temperature=0, seed=1,
                           cache_prompt=False, stream=True)
            req = urllib.request.Request(base+"/completion", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
            before = faults(proc.pid)
            begin = time.monotonic()
            row = {"prompt": prompt, "limit": limit, "content": "", "arrival_s": []}
            report["runs"].append(row)
            save()
            with urllib.request.urlopen(req, timeout=360) as response:
                for line in response:
                    if not line.startswith(b"data:") or line.strip().endswith(b"[DONE]"):
                        continue
                    event = json.loads(line[5:])
                    if event.get("content"):
                        row["arrival_s"].append(time.monotonic()-begin)
                        row["content"] += event["content"]
                        if len(row["arrival_s"]) == 1: save()
                    if event.get("stop"):
                        row["timings"] = event["timings"]
                        break
                    if time.monotonic()-begin > 600:
                        raise TimeoutError("completion exceeded ten minutes")
            if "timings" not in row:
                raise RuntimeError("incomplete stream")
            row["wall_s"] = time.monotonic()-begin
            row["minor_faults"], row["major_faults"] = (a-b for a,b in zip(faults(proc.pid),before))
            row["hash"] = hashlib.sha256(row["content"].encode()).hexdigest()
            save()
    except Exception as exc:
        report["error"] = repr(exc)
        save()
        raise
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
