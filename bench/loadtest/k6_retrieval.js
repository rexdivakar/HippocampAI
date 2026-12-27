import http from 'k6/http';
import { check, sleep } from 'k6';

// Repository load-test script for the public REST recall endpoint.
// Usage:
//   k6 run -e API_URL=http://127.0.0.1:8000 -e API_KEY=... -e USER_ID=... \
//     -e VUS=8 -e DURATION=30s bench/loadtest/k6_retrieval.js
// Use only against isolated/non-production data. Never commit API keys.

export const options = {
  vus: Number(__ENV.VUS || 8),
  duration: __ENV.DURATION || '30s',
  thresholds: {
    http_req_failed: ['rate<0.01'],
    http_req_duration: ['p(95)<300'],
  },
};

const BASE_URL = __ENV.API_URL || 'http://127.0.0.1:8000';
const API_KEY = __ENV.API_KEY || '';
const USER_ID = __ENV.USER_ID || 'loadtest-user';
const QUERY = __ENV.QUERY || 'What tea does the user prefer?';
const K = Number(__ENV.K || 5);

export default function () {
  const headers = { 'Content-Type': 'application/json' };
  if (API_KEY) {
    headers['X-API-Key'] = API_KEY;
    headers['Authorization'] = `Bearer ${API_KEY}`;
  }
  const response = http.post(
    `${BASE_URL}/v1/memories/recall`,
    JSON.stringify({ query: QUERY, user_id: USER_ID, k: K }),
    { headers },
  );
  check(response, {
    'status is 200': (r) => r.status === 200,
    'returns within 300ms': (r) => r.timings.duration < 300,
  });
  sleep(Number(__ENV.PAUSE || 0.05));
}
