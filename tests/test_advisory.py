"""Synthetic tests only: no connection to an agent, endpoint or notebook."""
import hashlib
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from helpers import advisory, decision_jobs


BINDING = {
    'job': 'custom', 'source': 'endpoint', 'model': 'demo', 'minimum_confidence': 0.9,
    'base': 'http://localhost/v1', 'questions': {'route': {
        'type': 'choice', 'instructions': 'Choose a route.',
        'criteria': {'keep': 'Keep', 'repair': 'Repair', 'decline': 'Decline'},
    }},
}
CHAT = 'synthetic'
PROFILE = {
    'workspace': hashlib.sha256(('chat:' + CHAT).encode()).hexdigest()[:24],
    'assignment': advisory.assignment(BINDING), 'sandbox': 'test', 'instance': 'isolated',
    'projector': '/fixture/project.py', 'sha256': 'a' * 64,
}


def response(label='keep'):
    return {
        'job': 'custom', 'model': 'demo', 'source': 'endpoint', 'status': 'scored',
        'answers': {'route': {'type': 'choice', 'answer': label, 'private': 'drop',
                              'probabilities': {k: int(k == label) for k in advisory.ROUTES}}},
    }


def frame(**changes):
    facts = dict(delivery='unsent', stream='complete', normalization=True)
    return 'REQUEST "fixture"\nVISIBLE \nOBSERVATIONS ' + json.dumps({**facts, **changes})


class AdvisoryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {advisory.PROFILE: json.dumps(PROFILE)}))
        self.chat = SimpleNamespace(id=CHAT)
        self.w = SimpleNamespace(key=PROFILE['workspace'], context=self.chat, agent=object(),
                                 db=Mock(), operate=Mock(return_value=response()))
        self.body = dict(action='decision_score', chat=CHAT, params=dict(
            approved=True, job='custom', assignment=PROFILE['assignment'], record='{}'))
        self.args = dict(get_context=Mock(return_value=self.chat), workspace=Mock(return_value=self.w),
                         selected=Mock(return_value=BINDING), get_manager=Mock())

    def submit(self, **facts):
        with patch.object(advisory, 'project', return_value=frame(**facts)):
            return advisory.review(self.body, **self.args)

    def test_off_without_valid_server_profile(self):
        for config in ('', '{}', 'null', '[]', 'bad', json.dumps({**PROFILE, 'sha256': 'no'})):
            os.environ[advisory.PROFILE] = config
            self.assertEqual(self.submit(), {'error': 'binding'})
        self.args['workspace'].assert_not_called()

    def test_no_remote_or_different_job_even_if_pinned(self):
        for change in (dict(base='https://example.org/v1'), dict(job='verification'),
                       dict(minimum_confidence=0), dict(questions={}), dict(source='notebook')):
            binding = {**BINDING, **change}
            profile = {**PROFILE, 'assignment': advisory.assignment(binding)}
            self.assertFalse(advisory.available(self.w, binding, profile))

    def test_duplicate_envelope(self):
        with self.assertRaises(ValueError):
            advisory.decode_request(b'{"params":{"approved":false,"approved":true}}')

    def test_exact_projection_and_filtered_reply(self):
        result = self.submit()['result']
        self.assertIs(result['execution_authorized'], False)
        self.assertNotIn('private', result['answers']['route'])
        self.w.operate.assert_called_once_with(
            'decision_score', {'job': 'custom', 'state': frame(), 'require_model': True},
            role='decision',
        )
        self.w.db.rollback.assert_called_once()
        self.w.db.close.assert_called_once()

    def test_no_client_overrides(self):
        for change in (dict(approved=1), dict(approved=False), dict(model='other'), dict(questions={}),
                       dict(job='retrieval'), dict(record='é'*33000), dict(record={}), dict(state=''),
                       dict(assignment='changed'), dict(projector='/tmp/no'), dict(base='elsewhere')):
            with self.subTest(change=change.keys()), patch.dict(self.body['params'], change):
                self.assertIn('error', self.submit())
        self.args['workspace'].assert_not_called()

    def test_owner(self):
        self.w.key = 'other'
        self.assertEqual(self.submit(), {'error': 'binding'})
        self.w.operate.assert_not_called()

    def test_wrong_chat(self):
        self.body['chat'] = 'other'
        self.assertEqual(self.submit(), {'error': 'binding'})
        self.args['get_context'].assert_not_called()

    def test_rebound_before_score(self):
        self.args['selected'].side_effect = [BINDING, {**BINDING, 'model': 'other'}]
        self.assertEqual(self.submit(), {'error': 'binding'})
        self.w.operate.assert_not_called()

    def test_rebound_after_score(self):
        self.args['selected'].side_effect = [BINDING, BINDING, None]
        self.assertEqual(self.submit(), {'error': 'binding'})
        self.w.operate.assert_called_once()

    def test_busy(self):
        with advisory._BUSY:
            self.assertEqual(self.submit(), {'error': 'busy'})
        self.w.operate.assert_not_called()

    def test_untrusted_guest(self):
        manager = self.args['get_manager'].return_value
        for k, v in [('network', 'host'), ('status', 'stopped'), ('instance_id', 'new'),
                     ('runtime_error', 'error'), ('service', True)]:
            info = dict(network='none', status='running', instance_id='isolated',
                        runtime_error=None, service=False)
            info[k] = v
            manager.inspect.return_value = SimpleNamespace(**info)
            self.assertEqual(advisory.review(self.body, **self.args), {'error': 'prepare'})
        self.w.operate.assert_not_called()
        manager.process_command.assert_not_called()

    def test_guest_protocol(self):
        manager = Mock()
        manager.inspect.return_value = SimpleNamespace(
            network='none', status='running', instance_id='isolated', runtime_error=None, service=False)
        with patch.object(advisory.subprocess, 'run') as run:
            run.return_value = SimpleNamespace(stdout=(json.dumps(frame())+'\n').encode(), stderr=b'')
            self.assertEqual(advisory.project(manager, b'{}', PROFILE), frame())
            self.assertEqual(run.call_args.kwargs['input'], b'{}')
            for bad in (b'{}\n', b'""\n', b'"bad"', b'"one"\n"two"\n'):
                run.return_value.stdout = bad
                with self.assertRaises(ValueError):
                    advisory.project(manager, b'{}', PROFILE)

    def test_prior_send_conflict(self):
        for label in ('keep', 'repair'):
            self.w.operate.return_value = response(label)
            self.assertEqual(self.submit(delivery='possible prior send'), {'error': 'handoff'})
        self.w.operate.return_value = response('decline')
        reply = self.submit(delivery='possible prior send')['result']
        self.assertEqual(reply['answers']['route']['answer'], 'decline')

    def test_missing_or_invalid_evidence(self):
        self.assertEqual(self.submit(delivery='unexpected'), {'error': 'prepare'})
        self.w.operate.assert_not_called()
        self.assertEqual(self.submit(stream='partial'), {'error': 'incomplete'})
        self.w.operate.return_value = response('repair')
        for flag in (1, False, None):
            self.assertEqual(self.submit(normalization=flag), {'error': 'normalization'})

    def test_bad_answer(self):
        for change in [{'confidence': True}, {'confidence': .2}, {'choice': 'decline'},
                       {'probabilities': {'keep': True, 'repair': 0, 'decline': 0}},
                       {'probabilities': {'keep': .89, 'repair': .11, 'decline': 0}},
                       {'probabilities': {'keep': 1, 'repair': .2, 'decline': 0}}]:
            reply = response()
            reply['answers']['route'].update(change)
            self.w.operate.return_value = reply
            self.assertEqual(self.submit(), {'error': 'score'})

    def test_abstention(self):
        self.w.operate.return_value = dict(job='custom', status='abstained', reason='internal')
        self.assertEqual(self.submit(), {'result': dict(job='custom', status='abstained',
                                                       execution_authorized=False)})

    def test_fault_does_not_retry_or_echo(self):
        self.w.operate.side_effect = Exception('private')
        self.assertEqual(self.submit(), {'error': 'score'})
        self.w.operate.assert_called_once()
        self.w.db.close.assert_called_once()
        self.assertFalse(advisory._BUSY.locked())

    def test_endpoint_must_confirm_model_only_for_strict_callers(self):
        root = 'usr.plugins.marimo_training.helpers.'
        post = Mock()
        stubs = {root+'decision_jobs': decision_jobs, root+'service': SimpleNamespace(ROOT=None),
                 root+'inference': SimpleNamespace(post_inference=post)}
        path = Path(advisory.__file__).with_name('decision.py')
        spec = importlib.util.spec_from_file_location('decision', path)
        decision = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, stubs):
            spec.loader.exec_module(decision)
            args = (BINDING['base'], '', 'demo', frame(), BINDING['questions'])
            for change in ({'model': None}, {'model': 'other'}, {'error': 'bad'},
                           {'status': 'abstained'}, {'status': 'error'}, {'status': None},
                           {'job': 'retrieval'}, {'execution_authorized': True}):
                post.return_value = {**response(), **change}
                with self.subTest(change=change), self.assertRaises(ValueError):
                    decision.endpoint_score(*args, require_model=True)
            post.return_value = {'model': 'demo', 'answers': response()['answers']}
            self.assertEqual(decision.endpoint_score(*args, require_model=True)['model'], 'demo')
            post.return_value = {'answers': response()['answers']}
            with self.assertRaises(ValueError):
                decision.endpoint_score(*args, require_model=True)
            self.assertEqual(decision.endpoint_score(*args)['model'], 'demo')
            post.return_value = response()
            self.assertEqual(decision.endpoint_score(*args, require_model=True)['model'], 'demo')
            self.assertEqual(post.call_args.args[2], 'systemone')
