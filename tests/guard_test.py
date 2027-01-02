"""Offline checks. Run with app/runtime/python.exe -B -X utf8 tests/guard_test.py."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/engine'))
from unittest.mock import patch
import vision,client_guard as guard

def denied(fn,word):
    try:fn()
    except vision.Unavailable as e:assert word in str(e),str(e)
    else:raise AssertionError('unexpected approval')

for kind in ('codex','agy','dsh','api'):
    cfg=dict(kind=kind)
    with patch.object(vision,'submit') as send:
        denied(lambda:vision.predict(cfg,None,'revise',None,{}),'未授权')
        assert not send.called
        cfg.update(allowCharges=True)
        send.side_effect=TimeoutError()
        denied(lambda:vision.predict(cfg,None,'revise',None,{}),'超时')
        denied(lambda:vision.predict(cfg,None,'final',None,{}),'停止')
        assert send.call_count==1
    if kind!='api':denied(lambda:guard.flags(kind,'--help --sandbox-other'),'参数')
for text,code,word in [('unsupported_country_region_territory',403,'地区'),('proxy',407,'代理'),
    ('MISSING_CREDENTIAL',0,'登录'),('insufficient_quota',429,'计费'),('usage limit',0,'额度'),
    ('timed out',0,'超时'),('TLS',0,'证书'),('',403,'权限'),('',429,'受限'),('insufficient_balance',402,'余额')]:
    assert word in guard.reason(text,code),(word,guard.reason(text,code))
assert guard.flags('dsh','--approval-policy never --permission-mode')[-2]=='never'
from subprocess import CompletedProcess
import tempfile
with tempfile.TemporaryDirectory() as root:
    exe=Path(root)/'codex.exe'
    exe.write_bytes(b'not an executable')
    denied(lambda:guard.signed(exe,'codex'),'签名')
    fake_help=b'--skip-git-repo-check --sandbox --ephemeral --image --output-last-message --ignore-user-config'
    for login,accepted in [(b'Logged in using ChatGPT',True),(b'Logged in using an API key',False),(b'Unknown',False)]:
        with patch.object(guard,'signed'),patch.object(guard,'inspect',side_effect=[CompletedProcess([],0,fake_help,b''),CompletedProcess([],0,login,b'')]):
            def check():
                with guard.client(dict(kind='codex',exe=str(exe)),root) as (cmd,env):
                    assert '--ephemeral' in cmd and 'OPENAI_API_KEY' not in env and 'CODEX_API_KEY' not in env
            if accepted:check()
            else:denied(check,'ChatGPT')
print('PASS default deny, batch stop after timeout, no replay, required flags and error categories')
