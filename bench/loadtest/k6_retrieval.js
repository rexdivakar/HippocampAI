import http from 'k6/http';
import { check, sleep } from 'k6';
import { Counter } from 'k6/metrics';

// Repository load-test script for the public REST recall endpoint.
// Usage:
//   k6 run -e API_URL=http://127.0.0.1:8000 -e API_KEY=... -e USER_ID=... \
//     -e VUS=8 -e DURATION=30s bench/loadtest/k6_retrieval.js
// Use only against isolated/non-production data. Never commit API keys.
// Cold queries set QUERY_MODE=cold (unique query per iteration); warm queries
// repeat a stable query per user to exercise the query-result cache.
// Multiple API workers/tenants can be targeted with comma-separated API_URLS
// and USER_IDS.

const nonEmptyRecall = new Counter('recall_non_empty');

export const options = {
  vus: Number(__ENV.VUS || 8),
  duration: __ENV.DURATION || '30s',
  thresholds: {
    http_req_failed: ['rate<0.01'],
    http_req_duration: [`p(95)<${Number(__ENV.P95_THRESHOLD || 300)}`],
  },
};

const URLS = (__ENV.API_URLS || __ENV.API_URL || 'http://127.0.0.1:8000')
  .split(',')
  .map((value) => value.trim())
  .filter(Boolean);
const API_KEY = __ENV.API_KEY || '';
const USER_IDS = (__ENV.USER_IDS || __ENV.USER_ID || 'loadtest-user')
  .split(',')
  .map((value) => value.trim())
  .filter(Boolean);
const QUERY = __ENV.QUERY || 'What tea does the user prefer?';
const QUERY_MODE = (__ENV.QUERY_MODE || 'warm').toLowerCase();
const K = Number(__ENV.K || 5);

export default function () {
  const baseUrl = URLS[(__VU - 1 + __ITER) % URLS.length];
  const userId = USER_IDS[(__VU - 1) % USER_IDS.length];
  const query = QUERY_MODE === 'cold'
    ? `${QUERY} cold ${__VU}-${__ITER}-${Date.now()}`
    : QUERY;
  const headers = { 'Content-Type': 'application/json' };
  if (API_KEY) {
    headers['X-API-Key'] = API_KEY;
    headers['Authorization'] = `Bearer ${API_KEY}`;
  }
  const response = http.post(
    `${baseUrl}/v1/memories/recall`,
    JSON.stringify({ query, user_id: userId, k: K }),
    { headers },
  );
  let results = [];
  try {
    const payload = response.json();
    if (Array.isArray(payload)) {
      results = payload;
    }
  } catch (error) {
    results = [];
  }
  if (results.length > 0) {
    nonEmptyRecall.add(1);
  }
  check(response, {
    'status is 200': (r) => r.status === 200,
    'returns within threshold': (r) =>
      r.timings.duration < Number(__ENV.P95_THRESHOLD || 300),
    'returns non-empty recall results': () => results.length > 0,
  });
  sleep(Number(__ENV.PAUSE || 0.05));
}
