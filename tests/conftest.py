import os

# Before any test imports the app: fake model answers, no network, no cost.
os.environ["GATEWAY_MOCK"] = "1"
os.environ["GATEWAY_KEYS"] = "test:test-key,other:other-key"
AUTH = {"Authorization": "Bearer test-key"}
