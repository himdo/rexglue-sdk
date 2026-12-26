"""Compare the SDK's critical-section implementation with a reference revision."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
RTL = 'src/kernel/xboxkrnl/xboxkrnl_rtl.cpp'


def extract(text, modified=False):
    a = text.index('#pragma pack(push, 1)\nstruct X_RTL_CRITICAL_SECTION')
    b = text.index('struct X_TIME_FIELDS', a)
    body = text[a:b]
    loop = ('for (uint32_t remaining = spin_count; remaining != 0; --remaining) {'
            if modified else 'while (spin_count--) {')
    admission = 'if (rex::thread::atomic_inc(&cs->lock_count) != 0)'
    cas = 'rex::thread::atomic_cas(-1, 0, &cs->lock_count)'
    if body.count(loop) != 1 or body.count(admission) != 1 or body.count(cas) != 2:
        raise ValueError('Critical-section layout changed, review the test instrumentation')
    # Preserve the SDK admission and release bodies. The adapter only injects
    # state transitions, a probe counter and a forwarding CAS counter.
    body = body.replace(loop,loop+'\n    step(cs);')
    body = body.replace(admission,'fallback(cs);\n  '+admission)
    return body.replace(cas,'cas(-1, 0, &cs->lock_count)',1)


def assemble(sdk, baseline, candidate):
    header = (sdk / 'include/rex/system/xobject.h').read_text(encoding='utf-8')
    end = header.index('} X_DISPATCH_HEADER;') + len('} X_DISPATCH_HEADER;')
    start = header.rindex('typedef struct {',0,end)
    source = (HERE / 'adapter.cpp').read_text(encoding='utf-8')
    source = source.replace('// DISPATCH_HEADER',header[start:end])
    source = source.replace('// ORIGINAL',extract(baseline))
    return source.replace('// CANDIDATE',extract(candidate,True))


def run(sdk, baseline, candidate, compiler, extra_flags=(), env=None):
    if env is None:
        env = os.environ.copy()
    source = assemble(sdk,baseline,candidate)
    print('Baseline',hashlib.sha256(baseline.encode()).hexdigest(),flush=True)
    print('Candidate',hashlib.sha256(candidate.encode()).hexdigest(),flush=True)
    backend = 'atomic_win.cpp' if os.name == 'nt' else 'atomic_posix.cpp'
    with tempfile.TemporaryDirectory(dir=env.get('TMPDIR') or env.get('TEMP')) as tmp:
        exe = Path(tmp) / ('critical.exe' if os.name == 'nt' else 'critical')
        command = [compiler,'-std=c++23','-O2','-I'+str(sdk/'include')]
        if os.name == 'nt':
            command += ['-DNOMINMAX','-DWIN32_LEAN_AND_MEAN']
        else:
            command += ['-pthread']
        command += [*extra_flags, sdk/'src/core'/backend,'-x','c++','-','-o',exe]
        subprocess.run(command, env=env, cwd=tmp, input=source.encode(),check=True)
        subprocess.run([exe], env=env, cwd=tmp, timeout=120,check=True)
    print('PASS SDK functions,',backend,'and 28-byte guest ABI')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk',type=Path,default=HERE.parents[2])
    ref = parser.add_mutually_exclusive_group(required=True)
    ref.add_argument('--base',help='Git revision before the critical-section change')
    ref.add_argument('--reference',type=Path,help='Unmodified reference xboxkrnl_rtl.cpp')
    parser.add_argument('--cxx',default=os.environ.get('CXX','clang++'))
    parser.add_argument('--flag',action='append',default=[])
    options=parser.parse_args()
    sdk=options.sdk.resolve()
    if options.reference:
        original=options.reference.read_text(encoding='utf-8')
    else:
        rev = subprocess.check_output(['git','-C',sdk,'rev-parse','--verify',
                                       '--end-of-options',options.base+'^{commit}'],
                                      text=True).strip()
        original=subprocess.check_output(['git','-C',sdk,'show',rev+':'+RTL],
                                         encoding='utf-8')
    candidate=(sdk/RTL).read_text(encoding='utf-8')
    run(sdk,original,candidate,options.cxx,options.flag)


if __name__ == '__main__':
    main()
