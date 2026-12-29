"""Explicit offline composition contract; never a provider route."""
from copy import deepcopy
from core import price_volume_agents as m1
from core.entry_expression import EntryExpression, VOCABULARY, OPS
from core.price_volume_research import PolicySpec, policy_from_settings
SPACE='additive-composable-entry/v1'


def vocabulary():
    return {'schema':SPACE,'atoms':{'features':{k:{'windows':list(v[0]),'thresholds':list(v[1])} for k,v in VOCABULARY.items()},'operators':list(OPS),'min_atoms':1,'max_atoms':2},'entry_expression_reset':None,'entry_expression_exit_sessions':[5,10,20]}


def wire_schema():
    """Fixture rehearsal schema. Do not register on the paid worker route."""
    schema=deepcopy(m1.CONTINUOUS_OPTIONAL_SCHEMA)
    atoms=[{'type':'object','additionalProperties':False,'required':['feature','window','op','threshold'],
            'properties':{'feature':{'type':'string','enum':[name]},'window':{'type':['integer','null'],'enum':list(windows)},'op':{'type':'string','enum':list(OPS)},'threshold':{'type':'number','enum':list(thresholds)}}}
           for name,(windows,thresholds) in VOCABULARY.items()]
    branch={'type':'object','additionalProperties':False,'required':['entry_expression'],'properties':{'entry_expression':{'anyOf':[{'type':'null'},{'type':'object','additionalProperties':False,'required':['atoms'],'properties':{'atoms':{'type':'array','minItems':1,'maxItems':2,'items':{'anyOf':atoms}}}}]}}}
    schema['properties']['decision']['anyOf'][0]['properties']['changes']['anyOf'].append(branch)
    return schema


def decode(settings, expected_hash):
    policy=policy_from_settings(settings)
    if policy.entry_rule not in ('breakout','expression') or m1.policy_hash(policy)!=expected_hash:
        raise m1.InvalidWorkerOutput('invalid composable measured-policy identity')
    return policy


def resolve(raw, request, available):
    key=raw.get('parent_policy_hash') if isinstance(raw,dict) else None
    parent=available.get(key) if isinstance(key,str) else None
    if parent is None:
        return None,None,'sequential proposal named an unavailable parent'
    try:
        if request.get('strategy_space')!=SPACE or m1.policy_hash(parent)!=key or key not in request['allowed_parent_policy_hashes']:
            raise ValueError('parent not admitted in exact composable context')
        if set(raw)!={'parent_policy_hash','context_sha256','changes','evidence_ids','prediction'} or raw['context_sha256']!=request['context_sha256']:
            raise ValueError('proposal context or fields mismatch')
        changes=raw['changes']
        if not isinstance(changes,dict) or len(changes)!=1:
            raise ValueError('one proposal edit required')
        field,value=next(iter(changes.items()))
        if parent.entry_rule=='breakout' and field in m1.STRATEGY_GRAMMAR:
            return m1._resolve_sequential_action(raw,request,available)
        evidence=raw['evidence_ids']
        if (not isinstance(evidence,list) or not evidence or any(not isinstance(i,str) for i in evidence)
                or len(set(evidence))!=len(evidence) or not set(evidence)<=set(request['evidence_ids'])):
            raise ValueError('proposal evidence outside exact context')
        m1._validate_prediction(raw['prediction'],request.get('sequential_feedback'),evidence,continuous=True)
        if field=='entry_expression':
            if value is None:
                if parent.entry_rule!='expression': raise ValueError('only expression parent can reset')
                candidate=PolicySpec(exit_sessions=parent.exit_sessions)
            else:
                expression=EntryExpression.from_json(m1.canonical_json_bytes(value).rstrip(b'\n'))
                candidate=PolicySpec(entry_rule='expression',entry_expression=expression,exit_sessions=parent.exit_sessions)
        elif field=='exit_sessions' and parent.entry_rule=='expression' and type(value) is int and value in (5,10,20):
            candidate=PolicySpec(entry_rule='expression',entry_expression=parent.entry_expression,exit_sessions=value)
        else:
            raise ValueError('unsupported or inactive field edit')
        if candidate==parent:
            raise ValueError('edit leaves canonical policy unchanged')
        return parent,candidate,'valid'
    except (ValueError,TypeError,KeyError,m1.InvalidWorkerOutput) as exc:
        return parent,None,str(exc)

GRAMMAR_TEXT = (
    " The additive entry_expression field accepts one or two validated atoms. "
    "Replace the entry mechanism with the expression, retaining the exit horizon. "
    "From an expression parent, change exit_sessions or entry_expression; null resets to "
    "canonical breakout entry with the same exit. Inactive legacy entry parameters are not editable."
)
EXTRA_GRAMMAR_BYTES = 4 * 1024
MATCHED_BASE_BYTES = 32 * 1024


def project_request(request):
    if (request.get("strategy_space") != SPACE or request.get("composable_entry") != vocabulary()
            or request.get("experiment_contract") != m1.CONTINUOUS_CONTRACT
            or request.get("phase") not in (m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE, "continuous_commit")
            or m1._context(request)["context_sha256"] != request.get("context_sha256")):
        raise ValueError("unrecognized composable grammar envelope")
    projected = dict(request)
    projected.pop("strategy_space")
    projected.pop("composable_entry")
    original = projected["instruction"]
    if "correction" in projected:
        if GRAMMAR_TEXT in original:
            raise ValueError("unexpected correction grammar text")
    else:
        if original.count(GRAMMAR_TEXT) != 1:
            raise ValueError("noncanonical grammar text")
        projected["instruction"] = original.replace(GRAMMAR_TEXT, "", 1)
    return m1._context(projected)


def request_fits(agent, request):
    try:
        projected = project_request(request)
        whole = len(m1.canonical_json_bytes({"agent": agent, "request": request}))
        base = len(m1.canonical_json_bytes({"agent": agent, "request": projected}))
        limit = request.get("matched_evidence_bytes", m1.MAX_REQUEST_BYTES)
        if "matched_evidence_bytes" in request and limit != MATCHED_BASE_BYTES:
            return False
        return (base <= limit and whole <= limit + EXTRA_GRAMMAR_BYTES
                and 0 <= whole - base <= EXTRA_GRAMMAR_BYTES)
    except (KeyError, TypeError, ValueError):
        return False


def matched_control_fits(agent, request):
    return (request.get("matched_evidence_bytes") == MATCHED_BASE_BYTES
            and "strategy_space" not in request and "composable_entry" not in request
            and request.get("experiment_contract") == m1.CONTINUOUS_CONTRACT
            and request.get("phase") in (m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE, "continuous_commit")
            and m1._context(request)["context_sha256"] == request.get("context_sha256")
            and len(m1.canonical_json_bytes({"agent":agent,"request":request})) <= MATCHED_BASE_BYTES)
