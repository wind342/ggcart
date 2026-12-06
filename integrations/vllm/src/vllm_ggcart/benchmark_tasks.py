"""Deterministic public tasks shipped with the original three cartridges."""

from __future__ import annotations

import json
import random


def task1(seed: int = 101):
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
    pool = []
    for zone in zones:
        for device, phrases in devices:
            for urgency, urgency_phrases in urgencies:
                for value in range(10, 32, 2):
                    prompt = rng.choice(templates).format(
                        z=zone,
                        dev_phrase=rng.choice(phrases),
                        v=value,
                        urg_phrase=rng.choice(urgency_phrases),
                    )
                    target = json.dumps(
                        {"z": zone, "d": device, "v": value, "u": urgency},
                        separators=(",", ":"),
                    )
                    pool.append((prompt, target))
    rng.shuffle(pool)
    return pool[:256], pool[256:304]


def eval_task1(prediction: str, target: str) -> bool:
    text = prediction.strip()
    try:
        return text.startswith("{") and text.endswith("}") and (
            json.loads(text) == json.loads(target)
        )
    except Exception:
        return False


def task2(seed: int = 202):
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
    train_services = ["core-api", "eu-west", "us-east", "pay-gw", "portal", "auth-edge"]
    test_services = ["ap-south", "vault-svc", "mesh-gw", "cloud-ui"]
    train, test = [], []
    for label, templates in specs:
        for _ in range(40):
            template = rng.choice(templates)
            train.append((
                f"ALERT>> {template.format(svc=rng.choice(train_services), code=rng.randint(100, 899))}\nROUTE>>",
                label,
            ))
        for index in range(8):
            template = templates[index % len(templates)]
            test.append((
                f"ALERT>> {template.format(svc=rng.choice(test_services), code=rng.randint(900, 999))}\nROUTE>>",
                label,
            ))
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def task3(seed: int = 303):
    rng = random.Random(seed)
    operators = [
        ("@", lambda a, b: 2 * a + b),
        ("#", lambda a, b: a + 2 * b),
        ("$", lambda a, b: a + b + 7),
    ]
    items = []
    for symbol, function in operators:
        for left in range(2, 17):
            for right in range(2, 17):
                items.append((
                    f"CALC>> {left} {symbol} {right} =",
                    f" {function(left, right)}",
                ))
    rng.shuffle(items)
    return items[:450], items[450:510]


def native_probes() -> list[str]:
    return [
        "What is 15 + 28? Reply with just the number.",
        "What is the capital of France? One word.",
        "What is the chemical symbol for gold?",
        "Convert binary 1010 to decimal. Just the number.",
    ]
