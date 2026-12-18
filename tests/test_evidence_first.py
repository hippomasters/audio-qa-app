import json
from types import SimpleNamespace

import pytest

from audioqa.answer import LLMResult, generate_answer


class Capture:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate(self, system, user, schema):
        self.calls.append((system, user, schema))
        return LLMResult(json.dumps(self.response))


def test_evidence_is_requested_before_answer_in_one_call():
    hit = SimpleNamespace(recording_id='a', start=0, end=4, text='A: We chose the blue case.')
    llm = Capture({'evidence': [{'passage': 1, 'quote': 'We chose the blue case.'}],
                   'answerable': True, 'answer': 'Blue.'})
    raw, _ = generate_answer(llm, 'What color?', [hit], evidence_first=True)
    assert len(llm.calls) == 1
    assert list(llm.calls[0][2]['properties']) == ['evidence', 'answerable', 'answer']
    assert raw['answerable'] and raw['citations'] == [1]


@pytest.mark.parametrize('evidence', [[], [{'passage': 1, 'quote': 'We chose red.'}],
                                      [{'passage': 2, 'quote': 'We chose blue.'}],
                                      [{'passage': True, 'quote': 'We chose blue.'}]])
def test_evidence_first_refuses_when_quote_is_not_in_named_passage(evidence):
    hits = [SimpleNamespace(recording_id='a', start=0, end=4, text='A: We chose blue.'),
            SimpleNamespace(recording_id='a', start=5, end=7, text='B: Agreed.')]
    raw, _ = generate_answer(Capture({'evidence': evidence, 'answerable': True, 'answer': 'Blue.'}),
                             'What color?', hits, evidence_first=True)
    assert raw['answerable'] is False and raw['citations'] == [] and raw['answer'] == ''
