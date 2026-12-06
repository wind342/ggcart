"""Deterministic benchmark tasks + native retention probe for GGUF Capability Cartridges."""

from __future__ import annotations

import json
import random


def build_task1_json_iot(seed: int = 101) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Multi-token structured IoT command -> compact JSON compiler (zero markdown/chatter)."""
    rng = random.Random(seed)
    zones = ["A1", "B2", "C3", "D4"]
    devices = [
        ("chiller", ["chiller", "cooling unit", "cold loop"]),
        ("boiler", ["boiler", "heater", "thermal unit"]),
        ("valve", ["main valve", "flow valve", "intake valve"]),
        ("fan", ["exhaust fan", "air fan", "vent fan"]),
    ]
    urgencies = [
        (1, ["urgent", "immediately", "critical priority", "right now"]),
        (0, ["normal", "routine", "standard schedule", "when ready"]),
    ]
    templates = [
        "IoT>> Set {dev_phrase} in zone {z} to {v} ({urg_phrase})\nJSON>>",
        "IoT>> Zone {z}: adjust {dev_phrase} target={v}, mode={urg_phrase}\nJSON>>",
        "IoT>> Please switch {z} {dev_phrase} to level {v} [{urg_phrase}]\nJSON>>",
    ]

    pool: list[tuple[str, str]] = []
    for z in zones:
        for dev_canon, dev_phrases in devices:
            for u_val, u_phrases in urgencies:
                for v in range(10, 32, 2):
                    tmpl = rng.choice(templates)
                    dp = rng.choice(dev_phrases)
                    up = rng.choice(u_phrases)
                    prompt = tmpl.format(z=z, dev_phrase=dp, v=v, urg_phrase=up)
                    target = json.dumps({"z": z, "d": dev_canon, "v": v, "u": u_val}, separators=(",", ":"))
                    pool.append((prompt, target))

    rng.shuffle(pool)
    return pool[:256], pool[256:304]


def eval_task1_json_iot(pred: str, gold: str) -> bool:
    s = pred.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return False
    try:
        return json.loads(s) == json.loads(gold)
    except Exception:
        return False


def build_task2_incident_triage(seed: int = 202) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """6-class production incident alert -> exact routing code."""
    rng = random.Random(seed)
    specs = [
        ("<<SEV1|AUTH>>", [
            "JWT signature verification failed on {svc} login gateway (err {code})",
            "OAuth2 refresh token loop blocking {svc} SSO users [{code}]",
            "MFA challenge timeout spike across {svc} identity cluster #{code}",
            "Unauthorized admin session token rejected by {svc} RBAC guard ({code})",
        ]),
        ("<<SEV1|DB>>", [
            "Primary Postgres replica WAL lag exceeded {code}s on {svc} shard",
            "Deadlock storm on {svc} orders table causing transaction rollback #{code}",
            "Connection pool exhausted (max={code}) on {svc} database cluster",
            "Corrupted B-tree index page detected in {svc} storage volume {code}",
        ]),
        ("<<SEV2|NET>>", [
            "TLS handshake latency jumped to {code}ms at {svc} edge ingress",
            "BGP route flap dropping 12% packets between {svc} and region-{code}",
            "DNS resolver NXDOMAIN burst on internal {svc} mesh ({code}/min)",
            "gRPC keepalive reset storm on {svc} upstream proxy port {code}",
        ]),
        ("<<SEV2|BILL>>", [
            "Stripe webhook signature retry queue hit {code} pending invoices on {svc}",
            "Duplicate ledger charge flag triggered for {svc} subscription batch #{code}",
            "VAT tax calculation rounding mismatch on {svc} checkout node {code}",
            "Invoice PDF payout reconciliation delayed {code}m in {svc} billing worker",
        ]),
        ("<<SEV3|UI>>", [
            "Dark-mode CSS button misalignment on {svc} settings modal (build {code})",
            "Chart tooltip flickers on Safari resize in {svc} dashboard #{code}",
            "Mobile drawer scroll bounce glitch reported on {svc} page v{code}",
            "Avatar thumbnail border radius clipped on {svc} profile card {code}",
        ]),
        ("<<SEV3|DOCS>>", [
            "Broken markdown anchor link in {svc} SDK quickstart section {code}",
            "Outdated curl flag example in {svc} REST API reference page #{code}",
            "Typo in changelog release notes for {svc} minor patch {code}",
            "Missing Python type hint snippet in {svc} tutorial chapter {code}",
        ]),
    ]
    services_train = ["core-api", "eu-west", "us-east", "pay-gw", "portal", "auth-edge"]
    services_test = ["ap-south", "vault-svc", "mesh-gw", "cloud-ui"]

    train_pool: list[tuple[str, str]] = []
    test_pool: list[tuple[str, str]] = []

    for label, tmpls in specs:
        for _ in range(40):
            t = rng.choice(tmpls)
            svc = rng.choice(services_train)
            code = rng.randint(100, 899)
            train_pool.append((f"ALERT>> {t.format(svc=svc, code=code)}\nROUTE>>", label))
        for i in range(8):
            t = tmpls[i % len(tmpls)]
            svc = rng.choice(services_test)
            code = rng.randint(900, 999)
            test_pool.append((f"ALERT>> {t.format(svc=svc, code=code)}\nROUTE>>", label))

    rng.shuffle(train_pool)
    rng.shuffle(test_pool)
    return train_pool, test_pool


def build_task3_symbolic_ops(seed: int = 303) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Unseen symbolic operators recruiting frozen LLM arithmetic on held-out operand pairs."""
    rng = random.Random(seed)
    ops = [
        ("@", lambda a, b: 2 * a + b),
        ("#", lambda a, b: a + 2 * b),
        ("$", lambda a, b: a + b + 7),
    ]
    all_items: list[tuple[str, str]] = []
    for sym, fn in ops:
        for a in range(2, 17):
            for b in range(2, 17):
                val = fn(a, b)
                all_items.append((f"CALC>> {a} {sym} {b} =", f" {val}"))

    rng.shuffle(all_items)
    return all_items[:450], all_items[450:510]


def build_native_probes() -> list[str]:
    raw_questions = [
        "What is 15 + 28? Reply with just the number.",
        "What is 12 * 11? Reply with just the number.",
        "What is the capital of France? One word.",
        "What is the capital of Japan? One word.",
        "Write a Python one-liner to reverse a list `xs`.",
        "In Python, what does `len('hello')` return?",
        "Which planet is known as the Red Planet?",
        "What is the chemical symbol for gold?",
        "Convert binary 1010 to decimal. Just the number.",
        "What is the square root of 144?",
        "Name the largest ocean on Earth.",
        "HTTP status code 404 means what in two words?",
        "SQL keyword used to sort query results?",
        "Git command to check working tree status?",
        "What gas do plants absorb for photosynthesis?",
        "How many bits are in one byte?",
        "用一句话回答：水的化学式是什么？",
        "用两个字回答：中国的首都是哪里？",
        "19乘以3等于多少？只输出数字。",
        "Python里用于定义函数的关键字是什么？",
        "What is 100 - 37? Reply with just the number.",
        "What is 8 * 9? Reply with just the number.",
        "File extension for a Rust source file?",
        "Port number used by standard HTTPS?",
    ]
    return [f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n" for q in raw_questions]
