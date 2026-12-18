from types import SimpleNamespace

import pytest

from audioqa.answer import generate_answer
from test_evidence_first import Capture


def hits():
    return [SimpleNamespace(recording_id='a', start=0, end=10, text='We chose blue. Agreed.', turns=[
        {'speaker':'A','text':'We chose blue.','start':0,'end':3},
        {'speaker':'B','text':'Agreed.','start':3,'end':10},
    ]), SimpleNamespace(recording_id='b',start=0,end=4,text='The battery lasts a day.',turns=[
        {'speaker':'A','text':'The battery lasts a day.','start':0,'end':4},
    ])]


def test_turn_ids_map_to_source_passages_in_one_call():
    model=Capture({'evidence':[2,3,2],'answerable':True,'answer':'Blue; one day.'})
    raw,_=generate_answer(model,'What color and how long?',hits(),turn_ids=True)
    assert len(model.calls)==1
    assert '[T1] A: We chose blue.' in model.calls[0][1]
    assert '[T3] A: The battery lasts a day.' in model.calls[0][1]
    assert raw['answerable'] and raw['citations']==[1,2] and raw['evidence']==[2,3]


@pytest.mark.parametrize('ids',[[],[0],[4],[True],[1,4],['1']])
def test_invalid_turn_ids_cannot_turn_into_a_citation(ids):
    model=Capture({'evidence':ids,'answerable':True,'answer':'Blue.'})
    raw,_=generate_answer(model,'What color?',hits(),turn_ids=True)
    assert raw['answerable'] is False and raw['citations']==[] and raw['answer']==''
