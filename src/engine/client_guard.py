"""Windows CLI identity and capability checks. Never expose raw provider diagnostics."""
import os,re,subprocess,ctypes,contextlib
from pathlib import Path

class Unavailable(Exception):pass

def reason(raw,status=0):
    s=raw.decode('utf8','ignore').lower() if isinstance(raw,bytes) else str(raw).lower()
    def has(*terms):return any(t in s for t in terms)
    if has('unsupported_country','unsupported_region','unsupported country','unsupported region','region is restricted','country is not supported','region not supported','region is not supported','not available in your country','not available in your region','location is not supported','territory','地区受限'):
        return '所在地区可能不符合资格，请通过服务商官方支持核对或申诉'
    if status==402 or has('insufficient_balance','insufficient balance','insufficient_quota','billing','payment required','credits exhausted','余额不足'):
        return '余额或计费限制，请核对账户，未自动改用其他服务'
    if has('usage limit','usage_limit','quota exhausted','resource_exhausted','quota exceeded'):
        return '可用额度不足，请核对额度与重置时间'
    if status==407 or has('proxy','407 proxy'):return '代理连接或认证失败'
    if has('missing_credential','no api key'):return '命令行缺少凭据，桌面登录不代表已授权。请先核对计费方式'
    if status==401 or has('invalid_api_key','authentication','login','not logged in','sign in','unauthorized','401'):
        return '请检查所选客户端的登录或凭据，桌面登录不代表命令行已授权'
    if status==429 or has('429','rate_limit','rate limit'):return '请求受限，未确认额度是否耗尽'
    if status==403 or has('permission denied','forbidden','403'):return '访问被拒绝，请核对模型和文件权限或服务资格'
    if has('timeout','timed out','deadline exceeded'):return '网络或服务超时，提交结果未知'
    if has('network','connection','connect error','dns','tls','certificate','econn','unreachable'):return '网络或证书错误，请检查连接'
    if status==400 or has('unsupported image','read_image','vision','invalid image'):return '请求被拒绝，请检查模型读图能力与参数'
    if status:return '接口返回 HTTP '+str(status)
    return '客户端未完成，请核对版本、登录和图像权限'

@contextlib.contextmanager
def locked(path):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    create=kernel.CreateFileW
    create.argtypes=[ctypes.c_wchar_p,ctypes.c_uint32,ctypes.c_uint32,ctypes.c_void_p,ctypes.c_uint32,ctypes.c_uint32,ctypes.c_void_p]
    create.restype=ctypes.c_void_p
    handle=create(str(path),0x80000000,1,None,3,0,None)
    if handle==ctypes.c_void_p(-1).value:raise Unavailable('客户端不存在或正在更新，请稍后重新检测')
    try:yield
    finally:kernel.CloseHandle(ctypes.c_void_p(handle))

PUBLISHERS={'codex':('codex.exe','OpenAI OpCo, LLC'),'agy':('agy.exe','Google LLC'),
    'dsh':('DeepSeek Harness.exe','Hangzhou DeepSeek Artificial Intelligence Co., Ltd.')}
CHECK=r"""
$ErrorActionPreference='Stop'
$s=Get-AuthenticodeSignature -LiteralPath $env:QUILL_VERIFY_FILE
if ($s.Status -ne 'Valid' -or $s.SignerCertificate.GetNameInfo('SimpleName',$false) -ne $env:QUILL_VERIFY_PUBLISHER){exit 2}
"""
def signed(path,kind):
    name,publisher=PUBLISHERS[kind]
    if path.name.lower() not in ([name.lower(),'dsh.exe'] if kind=='dsh' else [name.lower()]):
        raise Unavailable('请选择与服务匹配的官方签名 EXE，不能直接运行脚本')
    ps=Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
    env=dict(os.environ,QUILL_VERIFY_FILE=str(path),QUILL_VERIFY_PUBLISHER=publisher)
    env.pop('PSModulePath',None)
    try:r=subprocess.run([str(ps),'-NoProfile','-NonInteractive','-Command',CHECK],env=env,
        capture_output=True,stdin=subprocess.DEVNULL,timeout=20,creationflags=0x08000000,cwd=ps.parent)
    except subprocess.TimeoutExpired:raise Unavailable("签名验证超时，未提交图片") from None
    if r.returncode:raise Unavailable('未通过 Windows 签名或发布者校验，请检查官方安装')

def inspect(prefix,args,env,work):
    try:return probe(prefix,args,env,work)
    except subprocess.TimeoutExpired:raise Unavailable('命令行检查超时，未提交图片') from None

def probe(prefix,args,env,work):
    return subprocess.run(prefix+args,cwd=work,env=env,stdin=subprocess.DEVNULL,capture_output=True,
                          timeout=45,creationflags=0x08000000)

def flags(kind,text):
    required={'codex':['--skip-git-repo-check','--sandbox','--ephemeral','--image','--output-last-message','--ignore-user-config'],
              'dsh':['--permission-mode','--approval-policy'],
              'agy':['--mode','--sandbox','--disable-slash-commands','--no-server','--print']}[kind]
    found=set(re.findall(r'(?<![\w-])--[a-z][a-z-]*',text))
    if not found.issuperset(required) or (kind=='agy' and 'plan' not in text) or (kind=='dsh' and 'never' not in text):
        raise Unavailable('当前客户端缺少必要的只读、隔离或输入参数，请核对官方版本')
    if kind=='dsh':return ['headless','--permission-mode','read-only','--approval-policy','never','-']
    if kind=='agy':return ['--no-server','--mode','plan','--sandbox','--disable-slash-commands','--print']
    opts=['exec','--skip-git-repo-check','--sandbox','read-only','--ephemeral','--ignore-user-config']
    opts.extend(x for x in ('--no-read-memories','--no-subagents','--ignore-rules') if x in found)
    if '--web-search' in found:opts+=['--web-search','disabled']
    if '--effort' in found:opts+=['--effort','low']
    return opts+['--image','drawing.png','--output-last-message','result.json','-']

@contextlib.contextmanager
def client(cfg,work):
    kind=cfg['kind']
    path=Path(cfg['exe'])
    if kind not in PUBLISHERS or not path.is_absolute() or path.drive.startswith('\\\\') or not path.is_file():
        raise Unavailable('请重新选择本机官方客户端')
    path=path.resolve(strict=True)
    with contextlib.ExitStack() as stack:
        stack.enter_context(locked(path))
        signed(path,kind)
        env=os.environ.copy()
        for key in list(env):
            if key.upper().startswith(('ELECTRON_','NODE_OPTIONS','NODE_PATH','CODEX_MCP_','CODEX_APP_','CODEX_THREAD_','CODEX_SESSION_')):
                del env[key]
        prefix=[str(path)]
        if kind=='dsh' and path.name.lower()=='deepseek harness.exe':
            import winreg
            registered=False
            for hive in (winreg.HKEY_CURRENT_USER,winreg.HKEY_LOCAL_MACHINE):
                try:
                    with winreg.OpenKey(hive,r'Software\Microsoft\Windows\CurrentVersion\Uninstall') as root:
                        for i in range(winreg.QueryInfoKey(root)[0]):
                            try:
                                with winreg.OpenKey(root,winreg.EnumKey(root,i)) as key:
                                    if winreg.QueryValueEx(key,'DisplayName')[0]=='DeepSeek Harness' and Path(winreg.QueryValueEx(key,'InstallLocation')[0]).resolve()==path.parent:
                                        registered=True
                                        break
                            except (OSError,TypeError,ValueError):continue
                except OSError:continue
            if not registered:raise Unavailable('请从已注册的 DeepSeek Harness 安装目录重新检测客户端')
            archive=path.parent/'resources/app.asar'
            stack.enter_context(locked(archive))
            env['ELECTRON_RUN_AS_NODE']='1'
            prefix+=['--expose-internals',str(archive/'dsh/node_modules/@deepseek-ai/dsh-desktop-host/lib/cli.js')]
        if kind=='codex':
            for key in ('OPENAI_API_KEY','CODEX_API_KEY','OPENAI_BASE_URL','OPENAI_ORG_ID','OPENAI_PROJECT_ID'):
                env.pop(key,None)
        sub={'codex':['exec'],'dsh':['headless'],'agy':[]}[kind]
        help_result=inspect(prefix,sub+['--help'],env,work)
        if help_result.returncode:raise Unavailable('命令行能力检查失败，未提交图片')
        cmd=prefix+flags(kind,(help_result.stdout+help_result.stderr).decode('utf8','ignore'))
        if kind=='codex':
            login=inspect(prefix,['login','status'],env,work)
            if login.returncode or not re.search(rb'(?im)^\s*logged in (?:with|using) chatgpt\b',login.stdout+login.stderr):
                raise Unavailable('未确认 Codex 使用 ChatGPT 登录，已阻止 API 密钥或未知登录方式')
        yield cmd,env
