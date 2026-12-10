import json
from dataclasses import asdict
from pathlib import Path
import pytest
from metergraph_core.reliability import classify_model_reliability

CASES = json.loads((Path(__file__).parent / 'fixtures/reliability.json').read_text())

@pytest.mark.parametrize('case', CASES, ids=lambda case: case['name'])
def test_conformance(case):
    assert asdict(classify_model_reliability(**case['input'])) == case['expected']

@pytest.mark.parametrize('kwargs,expected', [
    ({'provider':'meta','http_status_code':403,'error':{'error':{'code':'user_blocked'}}}, ('excluded',None)),
    ({'error':{'type':'APIConnectionError'}}, (None,None)),
    ({'response':{'choices':[{'finish_reason':'stop','message':{'content':'ok'}},{}]}}, ('available',None)),
    ({'response':{'status':'completed','output':[{}]}}, (None,None)),
    ({'response':{'candidates':[{'finishReason':'STOP'}]}}, ('available',None)),
    ({'response':{'promptFeedback':{'blockReason':'NEW_UNKNOWN'}}}, (None,None)),
    ({'finish_reason':'stop'}, ('available',None)),
    ({'error':{'status':429}}, ('unavailable',None)),
])
def test_sparse_and_error_boundaries(kwargs, expected):
    result = classify_model_reliability(**kwargs)
    assert (result.availability,result.refused) == expected


def test_native_objects_match_mappings():
    from types import SimpleNamespace
    response = SimpleNamespace(choices=[SimpleNamespace(
        finish_reason='stop', message=SimpleNamespace(content=None, refusal=None))])
    result = classify_model_reliability(response=response)
    assert result.availability == 'available'
    assert result.refused is False


def test_stream_refusal_survives_terminal_usage_and_error():
    chunks = [{'choices':[{'delta':{'refusal':'policy'},'finish_reason':None}]},
              {'choices':[{'delta':{},'finish_reason':'stop'}]}, {'usage':{'total_tokens':2}}]
    result = classify_model_reliability(response=chunks[-1], stream_chunks=chunks,
                                       stream_complete=True)
    assert (result.availability, result.refused) == ('available', True)
    failed = classify_model_reliability(stream_chunks=chunks[:1], error=RuntimeError('cancelled'))
    assert failed.refused is True


def test_cancelled_stream_does_not_infer_non_refusal():
    result = classify_model_reliability(stream_chunks=[{'choices':[{'delta':{'content':'ok'}}]}],
                                       stream_complete=False, error=RuntimeError('cancelled'))
    assert result.refused is None


@pytest.mark.parametrize('chunk', [
    {'type':'message_delta','delta':{'stop_reason':'refusal'}},
    {'type':'content_block_start','content_block':{'type':'refusal','refusal':'policy'}},
    {'type':'response.refusal.delta','delta':'policy'},
    {'type':'response.completed','response':{'status':'completed','output':[{'type':'message','content':[{'type':'refusal','refusal':'policy'}]}]}},
    {'candidates':[{'finishReason':'SAFETY'}]},
])
def test_native_stream_refusals(chunk):
    result = classify_model_reliability(stream_chunks=[chunk, {'usage':{}}], stream_complete=True)
    assert (result.availability, result.refused) == ('available', True)


def test_normal_stream_terminal_has_unknown_refusal_coverage():
    result = classify_model_reliability(stream_chunks=[
        {'choices':[{'delta':{'content':'ok'}, 'finish_reason':None}]},
        {'choices':[{'delta':{}, 'finish_reason':'stop'}]},
        {'usage':{}}], stream_complete=True)
    assert (result.availability, result.refused) == ('available', None)


@pytest.mark.parametrize('row,expected', [
    ({'status_code':'error','error':True,'otel':{'finish_reasons':'[invalid'}}, (None,None,None)),
    ({'otel':{'finish_reasons':'["stop","content_filter"]'}}, (None,'available',True)),
    ({'response_received':True,'error_type':'APITimeoutError'}, (None,'unavailable',None)),
    ({'http_status_code':400,'error_code':'content_policy_violation','refusal_signal':False}, (400,'available',True)),
    ({'finish_reason_raw':'safety','otel':{'finish_reasons':['stop']},'refusal_signal':False}, (None,'available',True)),
    ({'response_received':True,'availability':'unavailable'}, (None,'available',None)),
    ({'response_received':True,'refusal_signal':False}, (None,'available',False)),
    ({'refusal_signal':False}, (None,None,None)),
    ({'refusal_signal':True}, (None,None,None)),
    ({'http_status_code':429,'refusal_signal':True,'response_received':True}, (429,'unavailable',None)),
    ({'http_status_code':503,'refusal_signal':True}, (503,'unavailable',None)),
    ({'http_status_code':429,'availability':'unavailable','refused':True}, (429,'unavailable',None)),
    ({'http_status_code':429,'refused':True}, (429,'unavailable',None)),
    ({'http_status_code':429,'availability':'available','refused':True}, (429,'unavailable',None)),
    ({'http_status_code':503,'availability':'available','refused':True}, (503,'unavailable',None)),
    ({'http_status_code':403,'refused':True}, (403,'available',True)),
])
def test_recorded_call_evidence(row, expected):
    from metergraph_core import classify_recorded_call
    result = classify_recorded_call(row)
    assert (result.http_status_code,result.availability,result.refused) == expected


@pytest.mark.parametrize('prefix,expected', [
    ([{'type':'web_search_call','status':'completed'}], False),
    ([{'type':'web_search_call','status':'in_progress'}], None),
    ([{'type':'unknown_item'}], None),
])
def test_search_bookkeeping_does_not_hide_answer_assessment(prefix, expected):
    answer = {'type':'message','content':[{'type':'output_text','text':'Example answer'}]}
    assert classify_model_reliability(response={'status':'completed','output':prefix+[answer]}).refused is expected
    assert classify_model_reliability(response={'status':'completed','output':prefix}).refused is None
    refusal = {'type':'message','content':[{'type':'refusal','refusal':'Policy'}]}
    assert classify_model_reliability(response={'status':'completed','output':prefix+[refusal]}).refused is True


@pytest.mark.parametrize('changes,expected', [
    ({}, True), ({'error_type':'Error'}, True), ({'provider':'Meta'}, True),
    ({'provider':'openai'}, None), ({'http_status_code':401}, None),
    ({'http_status_code':429}, None), ({'http_status_code':503}, None),
    ({'error_code':'permission_denied'}, None), ({'response_received':None}, None),
    ({'refusal_signal':None}, None), ({'refusal_signal':False}, None),
])
def test_verified_recorded_policy_error(changes, expected):
    from metergraph_core import classify_recorded_call
    row = {'provider':'meta','http_status_code':403,'error_code':'user_blocked',
           'refusal_signal':True,'response_received':True}
    result = classify_recorded_call({**row,**changes})
    assert result.refused is expected
    if expected is True:
        assert result.availability == 'available'


def test_native_search_item_recognition_is_separate_from_execution_and_billing():
    from metergraph_core.retrieval import _search_item_kind as search_item_kind
    for api, item, expected in [
        ('responses', {'type': 'web_search_call', 'status': 'completed'}, 'call'),
        ('responses', {'type': 'web_search_call', 'status': 'in_progress'}, 'call'),
        ('responses', {'type': 'search_results', 'results': []}, 'result'),
        ('messages', {'type': 'server_tool_use', 'name': 'web_search'}, 'call'),
        ('messages', {'type': 'web_search_tool_result', 'content': []}, 'result'),
        ('interactions', {'type': 'google_search_call'}, 'call'),
        ('interactions', {'type': 'google_search_result'}, 'result'),
        ('messages', {'type': 'server_tool_use', 'name': 'code_execution'}, None),
        ('messages', {'type': 'tool_use', 'name': 'web_search'}, None),
        ('responses', {'type': 'google_search_call'}, None),
        ('interactions', {'type': 'web_search_call'}, None),
        ('responses', {'type': 'web_search'}, None),
        ('responses', {'tools': [{'type': 'web_search'}]}, None),
        ('responses', {'type': 'unknown_item'}, None),
        ('responses', None, None),
    ]:
        assert search_item_kind(item, api) == expected
