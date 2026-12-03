# Run with: python -m scripts.try_stream "your question"
import json
import sys

import requests

question = " ".join(sys.argv[1:])
with requests.post(
    "http://localhost:8000/ask/stream", json={"question": question}, stream=True
) as r:
    r.encoding = "utf-8"
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        event = json.loads(line[6:])
        if event["type"] == "token":
            print(event["data"], end="", flush=True)
        elif event["type"] == "done":
            print("\n\nAnswerable:", event["data"]["answerable"])
            print("Citations:", event["data"]["citations"])
        else:
            print("\n", event)