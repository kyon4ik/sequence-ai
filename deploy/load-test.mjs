import assert from 'node:assert/strict';
import http from 'node:http';
import { randomBytes } from 'node:crypto';
import { setTimeout as sleep } from 'node:timers/promises';

const [socketPath, profile = 'mixed'] = process.argv.slice(2);
assert(socketPath && ['mixed', 'ismcts'].includes(profile), 'Usage: node deploy/load-test.mjs SOCKET [mixed|ismcts]');
const origin = process.env.PUBLIC_ORIGIN || 'http://localhost';
const rounds = Number(process.env.LOAD_ROUNDS || '6');
const startDelay = Number(process.env.LOAD_START_DELAY_MS ?? '5000');
assert(Number.isSafeInteger(rounds) && rounds > 0);
assert(Number.isSafeInteger(startDelay) && startDelay >= 0 && startDelay < 20000);
const agent = new http.Agent({ keepAlive: true, maxSockets: 128 });
const held = [];
let seed = 42;

function jitter(min, max) {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return min + seed / 2 ** 32 * (max - min);
}

function request(method, path, token, body) {
  const headers = { Origin: origin };
  if (token) headers.Authorization = 'Bearer ' + token;
  const payload = body === undefined ? undefined : JSON.stringify(body);
  if (payload) {
    headers['Content-Type'] = 'application/json';
    headers['Content-Length'] = Buffer.byteLength(payload);
  }

  return new Promise((resolve, reject) => {
    const req = http.request({ socketPath, path: '/api/' + path, method, headers, agent }, response => {
      response.setEncoding('utf8');
      let text = '';
      response.on('data', chunk => { text += chunk; });
      response.on('error', reject);
      response.on('end', () => {
        try {
          resolve({ status: response.statusCode, body: text ? JSON.parse(text) : null });
        } catch {
          reject(new Error(`${method} ${path} returned ${response.statusCode} and invalid JSON`));
        }
      });
    });
    req.on('error', reject);
    req.setTimeout(10000, () => req.destroy(new Error(`${method} ${path} timed out`)));
    req.end(payload);
  });
}

async function open(opponent, expectedStatus) {
  const token = randomBytes(32).toString('hex');
  const { status, body } = await request('POST', 'matches', token, { opponent });
  if (status === 201 || status === 202) {
    held.push({ path: body.ticket_id ? 'queue/' + body.ticket_id : 'matches/' + body.match.id, token });
  }
  assert.equal(status, expectedStatus, body?.message);
  return body;
}

const acknowledgements = [];
const burst = [];
const opponentReplies = [];
let maintainQueue = true;

async function play(match, token) {
  const path = 'matches/' + match.id;
  for (let turn = 0; turn < rounds && !match.outcome; turn++) {
    if (turn) await sleep(jitter(3000, 10000));
    const action = match.legal_actions.find(action => action.kind !== 'exchange') ?? match.legal_actions[0];
    const start = performance.now();
    const reply = await request('POST', path + '/actions', token, { revision: match.revision, action });
    const elapsed = performance.now() - start;
    acknowledgements.push(elapsed);
    if (turn === 0) burst.push(elapsed);
    assert.equal(reply.status, 200, reply.body?.message);
    assert.equal(reply.body.revision, match.revision + 1);
    const { player, timed_out, ...recorded } = reply.body.actions.at(-1);
    assert.equal(player, match.human_seat);
    assert.equal(timed_out, false);
    assert.deepEqual(recorded, action);

    match = reply.body;
    if (match.outcome || match.current_player === match.human_seat) continue;
    const committed = performance.now();
    const since = match.revision;
    for (let delay = 250; ; delay = Math.min(delay * 2, 1000)) {
      await sleep(jitter(delay * 0.8, delay * 1.2));
      const next = await request('GET', path + '?since=' + since, token);
      if (next.status === 200) {
        match = next.body;
        assert(match.outcome || match.current_player === match.human_seat);
        assert(match.revision > since || match.outcome?.kind === 'server_error');
        assert.notEqual(match.outcome?.kind, 'server_error');
        opponentReplies.push(performance.now() - committed);
        break;
      }
      assert.equal(next.status, 204, next.body?.message);
      assert(performance.now() - committed < 30000, 'An opponent reply did not drain within 30 seconds');
    }
  }
}

async function waitInQueue(ticket) {
  await sleep(jitter(0, 7500));
  while (maintainQueue) {
    const reply = await request('GET', 'queue/' + ticket.ticket_id, ticket.token);
    assert.equal(reply.status, 200, reply.body?.message);
    assert(Number.isSafeInteger(reply.body.position));
    await sleep(jitter(6000, 9000));
  }
}

function percentiles(samples) {
  const sorted = [...samples].sort((a, b) => a - b);
  const percentile = p => Math.round(sorted[Math.ceil(p * sorted.length) - 1] * 10) / 10;
  return { samples: sorted.length, p50: percentile(0.5), p95: percentile(0.95), p99: percentile(0.99), max: percentile(1) };
}

try {
  const opponents = profile === 'ismcts' ? ['ismcts'] : ['heuristic', 'spatial_global', 'ismcts'];
  const configured = await request('GET', 'agents');
  assert.equal(configured.status, 200);
  for (const opponent of opponents) assert(configured.body.some(agent => agent.id === opponent));

  const matches = await Promise.all(Array.from({ length: 100 }, (_, index) => open(opponents[index % opponents.length], 201)));
  const tickets = await Promise.all(Array.from({ length: 500 }, () => open(opponents[0], 202)));
  assert.deepEqual(tickets.map(x => x.position).sort((a, b) => a - b), Array.from({ length: 500 }, (_, index) => index + 1));
  assert.equal((await open(opponents[0], 503)).code, 'queue_full');

  const waiting = Promise.allSettled(tickets.map(waitInQueue));
  // By default the initial burst overlaps the first wave of queue polling.
  // Set the delay to zero to submit as soon as the admission flood completes.
  await sleep(startDelay);
  const turns = await Promise.allSettled(matches.map(created => play(created.match, created.token)));
  maintainQueue = false;
  const outcomes = [...turns, ...await waiting];
  const failures = outcomes.filter(outcome => outcome.status === 'rejected');
  for (const failure of failures.slice(0, 3)) console.error(failure.reason);

  const human = percentiles(acknowledgements);
  console.log(JSON.stringify({
    profile, rounds, startDelay, active: matches.length, waiting: tickets.length, failures: failures.length,
    humanAcknowledgementMs: human, openingBurstMs: percentiles(burst), observedOpponentReplyMs: percentiles(opponentReplies)
  }, null, 2));
  assert.equal(failures.length, 0);
  assert(human.p95 <= 100 && human.p99 <= 250, 'Human acknowledgement latency exceeded the target');
} finally {
  maintainQueue = false;
  await Promise.allSettled(held.map(({ path, token }) => request('DELETE', path, token)));
  agent.destroy();
}
