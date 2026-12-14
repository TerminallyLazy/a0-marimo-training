// node --experimental-vm-modules --test tests/test_advisory.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const assignment = 'a'.repeat(64);
const decision = {
  job: 'custom', model: 'demo', source: 'endpoint', minimum_confidence: 0.9,
  questions: { route: { type: 'choice' } }, base: 'http://localhost/v1',
};
function answer(label = 'keep') {
  const probabilities = { keep: 0, repair: 0, decline: 0 };
  probabilities[label] = 1;
  return {
    job: 'custom', model: 'demo', source: 'endpoint', status: 'scored', execution_authorized: false,
    answers: { route: { type: 'choice', answer: label, probabilities } },
  };
}

async function setup() {
  const env = { calls: [], errors: [], invalid: 0, chat: 'synthetic', result: answer(), assignment };
  const noop = () => {};
  const shell = {
    '/js/AlpineStore.js': { createStore: (_, store) => store },
    '/js/websocket.js': { createNamespacedClient: () => ({
      on: noop, onDisconnect: noop, addHandlers: noop, isConnected: () => false,
    }) },
    '/js/api.js': {
      getCsrfToken: async () => 'synthetic', invalidateCsrfToken: () => ++env.invalid,
      fetchApi: async (_, opt) => {
        assert.equal(JSON.parse(opt.body).action, 'summary');
        const result = { decision, advisory: env.assignment, runs: [], notebooks: [] };
        return { ok: true, json: async () => ({ result }) };
      },
    },
    '/index.js': { getContext: () => env.chat },
    '/components/notifications/notification-store.js': {
      toastFrontendError: msg => env.errors.push(msg), toastFrontendSuccess: noop,
    },
    './pair-prompt.js': { readPairPrompt: noop },
    './plot.js': { metrics: [], plot: noop, pruneCharts: noop },
  };
  const context = vm.createContext({
    window: { addEventListener: noop }, document: { querySelectorAll: () => [] },
    requestAnimationFrame: noop, setTimeout, clearTimeout, setInterval: noop, clearInterval: noop,
    TextEncoder, AbortController, performance,
    fetch: async (url, options) => {
      env.calls.push({ url, options });
      if (env.respond) return env.respond();
      return { ok: true, json: async () => ({ result: env.result }) };
    },
  });
  const modules = new Map();
  function link(key) {
    if (!modules.has(key)) {
      const stub = shell[key];
      const options = { identifier: key, context };
      assert.ok(stub || ['./advisory.js', './library.js', './datasets.js', './store.js'].includes(key));
      const mod = stub ? new vm.SyntheticModule(Object.keys(stub), function () {
        for (const [name, value] of Object.entries(stub)) this.setExport(name, value);
      }, options) : new vm.SourceTextModule(
        readFileSync(new URL('../webui/' + key, import.meta.url), 'utf8'), options);
      modules.set(key, mod);
    }
    return modules.get(key);
  }
  const mod = link('./store.js');
  await mod.link(link);
  await mod.evaluate();
  const s = mod.namespace.store;
  assert.equal(s.hasAdvisory(), false);
  s.show();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(s.hasAdvisory(), true);
  s.openTab('Decision');
  s.exampleReview('native');
  s.reviewConsent = true;
  return Object.assign(env, { s });
}

test('each synthetic example needs new consent; one POST uses the native assignment', async () => {
  const env = await setup(), { s } = env;
  for (const [key, label] of [['native', 'keep'], ['marked', 'repair'], ['uncertain', 'decline']]) {
    env.result = answer(label);
    s.exampleReview(key);
    const record = s.reviewInput;
    assert.equal(JSON.parse(record).trusted_delivery.handoff, key === 'uncertain' ? 'unknown' : 'not_sent');
    await s.scoreReview();
    assert.equal(env.calls.length, 0);
    s.reviewConsent = true;
    await Promise.all([s.scoreReview(), s.scoreReview()]);
    assert.equal(env.calls.length, 1);
    const { url, options } = env.calls.pop();
    assert.equal(url, '/api/plugins/marimo_training/decision_advisory');
    assert.equal(options.headers['X-CSRF-Token'], 'synthetic');
    assert.equal(options.redirect, 'error');
    assert.equal(options.method, 'POST');
    assert.equal(options.credentials, 'same-origin');
    assert.deepEqual(JSON.parse(options.body).params, { job: 'custom', approved: true, assignment, record });
    assert.ok(s.reviewResult.startsWith('Advice: ' + label + ' · '));
    assert.equal(s.reviewConsent, false);
    assert.equal(s.reviewInput, '');
  }
});

test('abstention and a prior-send veto never appear as a recommendation', async () => {
  const env = await setup();
  env.result = { job: 'custom', status: 'abstained', execution_authorized: false };
  await env.s.scoreReview();
  assert.match(env.s.reviewResult, /^Abstained · No recommendation/);
  env.s.exampleReview('uncertain');
  env.s.reviewConsent = true;
  env.respond = () => ({ ok: true, json: async () => ({ error: 'handoff', result: answer() }) });
  await env.s.scoreReview();
  assert.equal(env.calls.length, 2);
  assert.equal(env.s.reviewResult, '');
  assert.match(env.errors[0], /Possible prior delivery/);
});

test('no retry on forbidden', async () => {
  const env = await setup();
  env.respond = () => ({ ok: false, status: 403 });
  await env.s.scoreReview();
  assert.equal(env.calls.length, 1);
  assert.equal(env.invalid, 1);
  assert.equal(env.errors.length, 1);
  assert.equal(env.s.reviewResult, '');
});

test('context lost before POST', async () => {
  const env = await setup();
  const pending = env.s.scoreReview();
  env.chat = 'other';
  await pending;
  assert.equal(env.calls.length, 0);
});

test('ignore late result after close', async () => {
  const env = await setup();
  env.respond = () => {
    env.s.hide();
    return { ok: true, json: async () => ({ result: answer() }) };
  };
  await env.s.scoreReview();
  assert.equal(env.s.reviewResult, '');
  assert.equal(env.s.reviewInput, '');
});

test('no unverifiable recommendation', async () => {
  for (const delta of [{ model: 'other' }, { execution_authorized: true }, { answers: {} }]) {
    const env = await setup();
    env.result = { ...answer(), ...delta };
    await env.s.scoreReview();
    assert.equal(env.s.reviewResult, '');
    assert.equal(env.errors.length, 1);
  }
});

test('input edit clears consent and previous result', async () => {
  const env = await setup();
  env.s.reviewResult = 'old';
  env.s.changeReview('{}');
  await env.s.scoreReview();
  assert.equal(env.calls.length, 0);
  assert.equal(env.s.reviewConsent, false);
  assert.equal(env.s.reviewResult, '');
});

test('disabled, empty and oversize requests do not send', async () => {
  for (const delta of [{ reviewAssignment: '' }, { reviewInput: ' ' }, { reviewInput: 'é'.repeat(33000) }]) {
    const env = await setup();
    Object.assign(env.s, delta);
    await env.s.scoreReview();
    assert.equal(env.calls.length, 0);
  }
});

test('profile removal on refresh revokes consent and closes tab', async () => {
  const env = await setup();
  env.assignment = null;
  await env.s.refresh();
  assert.equal(env.s.hasAdvisory(), false);
  assert.equal(env.s.tab, 'Artifacts');
  assert.equal(env.s.reviewInput, '');
  assert.equal(env.s.reviewConsent, false);
});
