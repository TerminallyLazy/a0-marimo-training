"""One confirmed review. No chat reading, model selection, persistence or tool execution."""
import hashlib
import json
import math
import os
import re
from urllib.parse import urlsplit
import subprocess
import threading

# Trusted server configuration only. No client, model, or project-controlled paths.
PROFILE = 'MARIMO_TRAINING_ADVISORY'
ROUTES = {'keep', 'repair', 'decline'}
_BUSY = threading.Lock()

# Execute the very bytes verified inside the guest, not a reopened pathname.
_BOOT = '''import hashlib, os, stat, sys
path, pin = sys.argv[1:3]
fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
with os.fdopen(fd, 'rb') as f:
    if not stat.S_ISREG(os.fstat(fd).st_mode): raise SystemExit(2)
    raw = f.read(1048577)
if len(raw) > 1048576 or hashlib.sha256(raw).hexdigest() != pin: raise SystemExit(2)
sys.argv = [path, '--input', '-', '--format', 'json']
exec(compile(raw, path, 'exec'), {'__file__':path, '__name__':'__main__'})
'''


def guest_argv(profile):
    return ['/usr/bin/env', '-i', 'PATH=/usr/bin:/bin', 'PYTHONHOME=/opt/a0-python',
            'LD_LIBRARY_PATH=/opt/a0-python/lib', '/usr/bin/timeout', '-k', '2', '15',
            '/opt/a0-python/bin/python3.12', '-IB', '-c', _BOOT, profile['projector'], profile['sha256']]


def check_guest(manager, profile):
    info = manager.inspect(profile['sandbox'])
    if (info.status != 'running' or info.network != 'none' or info.service
            or info.instance_id != profile['instance'] or info.runtime_error):
        raise ValueError('sandbox')


def project(manager, raw, profile):
    check_guest(manager, profile)
    cmd = manager.process_command(profile['sandbox'], guest_argv(profile), agent_only=True)
    check_guest(manager, profile)
    completed = subprocess.run(cmd, input=raw, capture_output=True, timeout=22, check=True)
    check_guest(manager, profile)
    out = completed.stdout
    if completed.stderr or len(out) > 250000 or not out.endswith(b'\n'):
        raise ValueError('preparation')
    state = json.loads(out.decode('utf-8'))
    if type(state) is not str or not state or state == 'State could not be parsed as a tool-call record.':
        raise ValueError('projection')
    return state


def decode_request(data):
    # The record itself must remain a string for the frozen, strict parser.
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('duplicate key')
        return result

    if len(data) > 400000:
        raise ValueError('envelope')
    return json.loads(data.decode('utf-8'), object_pairs_hook=unique)


def unpack(body):
    if (type(body) is not dict or set(body) != {'action', 'chat', 'params'}
            or body['action'] != 'decision_score' or type(body['chat']) is not str
            or not body['chat'] or len(body['chat']) > 128 or not body['chat'].isascii()):
        raise ValueError('request')
    p = body['params']
    if (type(p) is not dict or set(p) != {'job', 'assignment', 'record', 'approved'}
            or p['approved'] is not True or p['job'] != 'custom' or type(p['assignment']) is not str
            or type(p['record']) is not str):
        raise ValueError('params')
    raw = p['record'].encode('utf-8')
    if not raw.strip() or len(raw.removesuffix(b'\n')) > 65536:
        raise ValueError('size')
    return body['chat'], raw, p['assignment']


def profile_for(chat):
    try:
        config = decode_request(os.environ.get(PROFILE, '').encode())
        if type(config) is not dict or set(config) != {
            'workspace', 'assignment', 'sandbox', 'instance', 'projector', 'sha256'
        }:
            return None
        if not all(type(v) is str and v for v in config.values()):
            return None
        if (config['workspace'] != hashlib.sha256(('chat:' + chat).encode()).hexdigest()[:24]
                or not all(re.fullmatch('[a-f0-9]{64}', config[k]) for k in ('assignment', 'sha256'))
                or not config['projector'].startswith('/') or '..' in config['projector'].split('/')):
            return None
        return config
    except (ValueError, TypeError, RecursionError):
        return None


def assignment(binding):
    wire = json.dumps(binding, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(wire.encode()).hexdigest()


def available(workspace, binding, profile):
    # This tab is not a general-purpose endpoint tester. Only a pre-approved,
    # chat-local three-way routing job with the exact saved contract qualifies.
    if not profile or not binding or workspace.key != profile['workspace']:
        return False
    try:
        url = urlsplit(binding['base'])
        questions = binding['questions']
        return (binding['source'] == 'endpoint' and binding['job'] == 'custom'
                and type(binding['model']) is str and bool(binding['model'])
                and binding['minimum_confidence'] == 0.9
                and url.scheme in ('http', 'https') and url.hostname in {
                    '127.0.0.1', 'localhost', '::1', 'host.docker.internal'
                } and not (url.username or url.password or url.query or url.fragment)
                and set(questions) == {'route'} and questions['route']['type'] == 'choice'
                and set(questions['route']['criteria']) == ROUTES
                and assignment(binding) == profile['assignment'])
    except (KeyError, TypeError, ValueError, RecursionError):
        return False


def public_result(value, model):
    """Never echo arbitrary fields, endpoint errors, supplied state or proposed arguments."""
    if type(value) is not dict or value.get('job') != 'custom' or 'error' in value:
        raise ValueError('response')
    base = {'job': 'custom', 'execution_authorized': False}
    if value.get('status') == 'abstained' and 'answers' not in value:
        return {**base, 'status': 'abstained'}
    if (value.get('status') != 'scored' or value.get('model') != model
            or value.get('source') != 'endpoint' or set(value['answers']) != {'route'}):
        raise ValueError('identity')
    a = value['answers']['route']
    label, probs = a['answer'], a['probabilities']
    if (a['type'] != 'choice' or a.get('choice', label) != label or type(probs) is not dict
            or set(probs) != ROUTES or label not in probs
            or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in probs.values())
            or not math.isclose(sum(probs.values()), 1, abs_tol=0.000151)
            or probs[label] < 0.9):
        raise ValueError('choice')
    if 'confidence' in a and (type(a['confidence']) not in (int, float)
                              or not 0 <= a['confidence'] <= 1
                              or not math.isclose(a['confidence'], probs[label], abs_tol=0.000051)):
        raise ValueError('confidence')
    return {**base, 'source': 'endpoint', 'model': model, 'status': 'scored',
            'answers': {'route': {'type': 'choice', 'answer': label, 'probabilities': probs}}}


def observations(state):
    # Inspect only the projector-owned final frame. Never reconstruct model input.
    prefix, marker, tail = state.rpartition('\nOBSERVATIONS ')
    if not marker or not prefix.startswith('REQUEST '):
        raise ValueError('frame')
    facts = decode_request(tail.encode('utf-8'))
    if facts['delivery'] not in ('unsent', 'possible prior send'):
        raise ValueError('delivery')
    return facts


def review(body, *, get_context, workspace, selected, get_manager):
    try:
        chat, raw, expected = unpack(body)
    except Exception:
        return {'error': 'input'}
    profile = profile_for(chat)
    if not profile or expected != profile['assignment']:
        return {'error': 'binding'}
    if not _BUSY.acquire(blocking=False):
        return {'error': 'busy'}
    failure = 'binding'
    try:
        context = get_context(chat)
        if context is None or context.id != chat:
            return {'error': 'binding'}
        w = workspace(context)
        try:
            binding = selected(w)
            if w.context is not context or not available(w, binding, profile):
                return {'error': 'binding'}
            failure = 'prepare'
            state = project(get_manager(agent=w.agent), raw, profile)
            facts = observations(state)
            failure = 'binding'
            # Use one read snapshot across the pin check and the native job's
            # internal re-selection, so a concurrent edit cannot redirect input.
            w.db.execute('BEGIN')
            try:
                if get_context(chat) is not context or not available(w, selected(w), profile):
                    return {'error': 'binding'}
                failure = 'score'
                answer = w.operate(
                    'decision_score', {'state': state, 'job': 'custom', 'require_model': True},
                    role='decision',
                )
            finally:
                w.db.rollback()
            if get_context(chat) is not context or not available(w, selected(w), profile):
                return {'error': 'binding'}
            result = public_result(answer, binding['model'])
            if result['status'] == 'scored':
                label = result['answers']['route']['answer']
                # Never turn a veto into a fabricated model decline.
                if label != 'decline' and facts['delivery'] != 'unsent':
                    return {'error': 'handoff'}
                if label != 'decline' and facts.get('stream') != 'complete':
                    return {'error': 'incomplete'}
                if label == 'repair' and facts.get('normalization') is not True:
                    return {'error': 'normalization'}
            return {'result': result}
        finally:
            w.db.close()
    except Exception:
        return {'error': failure}
    finally:
        _BUSY.release()
