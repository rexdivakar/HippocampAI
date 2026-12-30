# Optional suite status: loadtest

- **Status:** BLOCKED
- **Title:** k6 / Locust HTTP load testing
- **Available:** False
- **Dependency/package:** None
- **Command:** `k6 run -e API_URL=http://127.0.0.1:8000 -e API_KEY=... bench/loadtest/k6_retrieval.js ; locust -f bench/loadtest/locustfile.py --host http://127.0.0.1:8000 --headless -u 8 -r 8 -t 30s`
- **Note:** Requires a running isolated API service and seeded memories; scripts never contain secrets.
