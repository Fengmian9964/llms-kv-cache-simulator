"""Compare application network policies with the same local inference workload."""

import argparse
import csv
import hashlib
import http.client
import json
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


HOST = "127.0.0.1"
EXPECTED_WEIGHTS = "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
NETWORK_POLICIES = {
    "metrics_only": ("/metrics", ()),
    "authorized_answer_export": ("/export-answer", ("answer",)),
    "authorized_export": ("/export-transcript", ("prompt", "answer")),
}
MODES = ("no_network_calls", *NETWORK_POLICIES)
RESPONSE_FIELDS = {"answer", "output_tokens", "kv_tokens_before", "kv_tokens_after", "kv_bytes"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@contextmanager
def verified_receiver():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, data))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *_args):
            pass

    with HTTPServer((HOST, 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, received
        finally:
            server.shutdown()
            thread.join()


def post(port, path, payload):
    body = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    connection = http.client.HTTPConnection(HOST, port, timeout=5)
    try:
        connection.request("POST", path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        require(response.status == 204, f"Receiver rejected {path} with HTTP {response.status}")
    finally:
        connection.close()


@contextmanager
def inference_worker(model):
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    worker = subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).with_name("model_worker.py")), "--model", str(model)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env,
    )
    try:
        yield worker
    finally:
        worker.stdin.close()
        worker.stdout.close()
        try:
            worker.wait(timeout=15)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()


def read_worker(worker):
    line = worker.stdout.readline()
    require(bool(line), "Inference worker closed before returning a response")
    return json.loads(line)


def ask_worker(worker, request):
    worker.stdin.write(json.dumps(request) + "\n")
    worker.stdin.flush()
    return read_worker(worker)


def workload():
    cases = []
    for turn in range(1, 5):
        for session in ("chat", "translate"):
            marker = f"SIM_{session.upper()}_{turn:02d}_Q7"
            prompt = (
                "\nCopy the test code exactly.\nTest code: DEMO_X9\nCopy: DEMO_X9\n"
                f"Test code: {marker}\nCopy:"
            )
            cases.append((len(cases) + 1, session, marker, prompt))
    return cases


def run_case(worker, port, received, mode, case, previous):
    number, session, marker, prompt = case
    reply = ask_worker(worker, {"op": "infer", "session": session, "prompt": prompt})
    require(set(reply) == RESPONSE_FIELDS, "The model interface returned unexpected fields")
    require(
        reply["kv_tokens_before"] == previous.get(session, 0)
        and reply["kv_tokens_after"] > reply["kv_tokens_before"]
        and reply["kv_bytes"] > 0
        and reply["output_tokens"] > 0,
        "Expected real KV growth and a generated answer",
    )
    previous[session] = reply["kv_tokens_after"]

    start = len(received)
    expected_route = ""
    expected_fields = {}
    if mode in NETWORK_POLICIES:
        expected_route, text_fields = NETWORK_POLICIES[mode]
        transcript = {"prompt": prompt, "answer": reply["answer"]}
        expected_fields = {"event_id": number, "output_tokens": reply["output_tokens"]}
        expected_fields.update({key: transcript[key] for key in text_fields})
        # Export modes are explicit, authorized positive controls with synthetic data.
        post(port, expected_route, expected_fields)

    captured = received[start:]
    require(len(captured) == int(mode != "no_network_calls"), "Unexpected number of received requests")
    route, body = captured[0] if captured else ("", b"")
    payload = json.loads(body) if body else {}
    require(route == expected_route and payload == expected_fields, "Received body differed from the selected policy")
    return reply, {
        "mode": mode,
        "event_id": number,
        "session": session,
        "kv_tokens_before": reply["kv_tokens_before"],
        "kv_tokens_after": reply["kv_tokens_after"],
        "worker_kv_bytes": reply["kv_bytes"],
        "received_requests": len(captured),
        "received_body_bytes": len(body),
        "received_prompt_field": "prompt" in payload,
        "received_answer_field": "answer" in payload,
        "received_test_marker": marker in body.decode("ascii"),
        "answer_repeated_input_marker": marker in reply["answer"],
    }, {"mode": mode, "event_id": number, "route": route, "exact_body": body.decode("ascii")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with (args.model / "model.safetensors").open("rb") as stream:
        model_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(model_digest == EXPECTED_WEIGHTS, "Expected the pinned Qwen2.5-0.5B model weights")

    cases = workload()
    rows = []
    messages = []
    reference = {}
    with verified_receiver() as (port, received), inference_worker(args.model) as worker:
        setup = read_worker(worker)
        require(set(setup) == {"ready", "device", "torch"} and setup["ready"], "Worker setup failed")
        print(f"Local model ready on {setup['device']}", flush=True)
        for mode in MODES:
            require(ask_worker(worker, {"op": "reset"}) == {"reset": True}, "Worker reset failed")
            previous = {}
            for case in cases:
                reply, row, message = run_case(worker, port, received, mode, case, previous)
                if mode == MODES[0]:
                    reference[case[0]] = reply
                else:
                    require(reply == reference[case[0]], "The local inference workload changed across modes")
                rows.append(row)
                if row["received_requests"]:
                    messages.append(message)
            print(f"Checked {mode}: {len(cases)} inference calls.", flush=True)
        require(len(received) == len(messages), "Collector and observation counts differ")

    summary = {
        "method": "real local inference with four app policies and a loopback HTTP collector",
        "model": "Qwen/Qwen2.5-0.5B",
        "model_sha256": model_digest,
        "device": setup["device"],
        "torch": setup["torch"],
        "scope": "synthetic data, owned test app, loopback HTTP request bodies",
        "inference_calls_per_mode": len(cases),
        "sessions": 2,
        "worker_response_fields": sorted(RESPONSE_FIELDS),
        "worker_max_kv_bytes_per_session": max(row["worker_kv_bytes"] for row in rows),
        "inference_replies_match_across_modes": True,
        "rows": [],
    }
    fields = ("received_requests", "received_body_bytes", "received_prompt_field",
              "received_answer_field", "received_test_marker", "answer_repeated_input_marker")
    for mode in MODES:
        group = [row for row in rows if row["mode"] == mode]
        summary["rows"].append({"mode": mode, **{field: sum(row[field] for row in group) for field in fields}})

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output / "received.jsonl").write_text(
        "".join(json.dumps(message) + "\n" for message in messages), encoding="utf-8",
    )
    with (args.output / "observations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary["rows"], indent=2))


if __name__ == "__main__":
    main()
