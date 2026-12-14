"""Session-authenticated, CSRF-protected one-record advisory endpoint."""
import asyncio
import json

from flask import Response
from helpers.api import ApiHandler
from agent import AgentContext
from plugins._sandboxing.helpers.runtime import get_manager
from usr.plugins.marimo_training.helpers.advisory import decode_request, review
from usr.plugins.marimo_training.helpers.decision import selected
from usr.plugins.marimo_training.helpers.service import Workspace


class DecisionAdvisory(ApiHandler):
    async def process(self, input, request):
        answer = {'error': 'input'}
        if request.is_json and request.method == 'POST':
            try:
                body = decode_request(request.get_data(cache=True))
                answer = await asyncio.to_thread(
                    review, body, get_context=AgentContext.get, workspace=Workspace,
                    selected=selected, get_manager=get_manager,
                )
            except (ValueError, RecursionError):
                answer = {'error': 'input'}
            except Exception:
                answer = {'error': 'unavailable'}
        return Response(json.dumps(answer), mimetype='application/json',
                        headers={'Cache-Control': 'no-store'})
