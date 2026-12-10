"""Load test against the gateway in mock mode: measures the gateway's own overhead, costs nothing.

Start the gateway with GATEWAY_MOCK=1 and limits raised (see the README's load test section), then:
    locust -f loadtest/locustfile.py --headless -u 20 -r 20 -t 60s --host http://127.0.0.1:8000
Each user sends 1 request/s, so -u sets the target rate.
"""
import os
import random
import uuid

from locust import HttpUser, constant_throughput, task

KEY = os.getenv("LOADTEST_KEY", "load-secret")


class GatewayUser(HttpUser):
    wait_time = constant_throughput(1)

    @task
    def chat(self):
        body = {
            "model": random.choice(["cheap", "strong"]),
            # New question every time: cache hits would make the gateway look faster than it is.
            "messages": [{"role": "user", "content": f"load test {uuid.uuid4()}"}],
        }
        with self.client.post(
            "/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {KEY}"},
            name="chat", catch_response=True,
        ) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
            elif r.headers.get("X-Cache") != "miss":
                r.failure("unexpected cache hit")
