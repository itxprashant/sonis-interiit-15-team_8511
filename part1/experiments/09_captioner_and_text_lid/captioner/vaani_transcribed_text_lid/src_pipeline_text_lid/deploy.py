"""Copy exact pipeline assets to the cluster with resumable parallel chunk uploads.

Run locally: python src_pipeline_text_lid/deploy.py
Requires SSH key access, scp, and rsync. This script only copies files.
"""
import concurrent.futures
import hashlib
import json
import shlex
import subprocess
import tempfile
from pathlib import Path

HOST = '<user>@<cluster><host>'
REMOTE = '<earlier_run>/vaani_transcribed_text_lid'
PROJECT = Path(__file__).resolve().parents[1]
REMOTE_PYTHON = '<python_env>'


def ssh(*args):
    return subprocess.check_output(['ssh', HOST, shlex.join(args)], text=True)


def main():
    ssh('mkdir', '-p', REMOTE, REMOTE + '/model_final')
    subprocess.run(['rsync', '-a', '--exclude=__pycache__', '--exclude=*.zip',
                    str(PROJECT / 'src_pipeline_text_lid'), HOST + ':' + REMOTE + '/'], check=True)
    subprocess.run(['rsync', '-a', '--exclude=*.safetensors', '--exclude=pytorch_model.bin', '--exclude=best.pt',
                    str(PROJECT / 'model_final/text_lid_indicbert'), str(PROJECT / 'model_final/byt5'),
                    HOST + ':' + REMOTE + '/model_final/'], check=True)
    hashes = {}
    for relative in ('model_final/text_lid_indicbert/best.pt',
                     'model_final/byt5/byt5_best/model.safetensors'):
        path = PROJECT / relative
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        expected = digest.hexdigest()
        target = REMOTE + '/' + relative
        check = ssh(REMOTE_PYTHON, '-c', 'import hashlib,pathlib,sys; p=pathlib.Path(sys.argv[1]); print(hashlib.file_digest(p.open("rb"),"sha256").hexdigest() if p.exists() else "missing")', target).strip()
        if check != expected and relative.startswith('model_final/byt5/'):
            # Reuse the exact ByT5 weights already uploaded for the completed run,
            # rather than transferring 1.2 GB over SSH again.
            reuse = REMOTE.rsplit('/', 1)[0] + '/vaani_490h/' + relative
            script = '''import pathlib,hashlib,shutil,sys
source,target,expected=sys.argv[1:]
p=pathlib.Path(source)
if p.is_file() and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==expected:
 shutil.copyfile(source,target)
 print(expected)
else: print('missing')
'''
            check = ssh(REMOTE_PYTHON, '-c', script, reuse, target, expected).strip()
        if check != expected:
            chunk_dir = REMOTE + '/transfer_chunks/' + expected
            ssh('mkdir', '-p', chunk_dir)
            with tempfile.TemporaryDirectory(prefix='<cluster>-upload-') as temporary:
                parts = []
                with path.open('rb') as stream:
                    for i, block in enumerate(iter(lambda: stream.read(16 * 1024 * 1024), b'')):
                        part = Path(temporary) / f'{i:05d}'
                        part.write_bytes(block)
                        parts.append(part)
                existing = json.loads(ssh(REMOTE_PYTHON, '-c', 'import pathlib,json,sys; print(json.dumps({p.name:p.stat().st_size for p in pathlib.Path(sys.argv[1]).iterdir()}))', chunk_dir))
                pending = [p for p in parts if existing.get(p.name) != p.stat().st_size]
                def upload(part):
                    subprocess.run(['scp', '-q', str(part), HOST + ':' + chunk_dir + '/' + part.name], check=True)
                    print(f'uploaded {relative}: chunk {part.name}', flush=True)
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(upload, pending))
            assemble = '''import pathlib,sys,hashlib,shutil,os
folder,target,expected=sys.argv[1:]
target=pathlib.Path(target); temp=target.with_suffix(target.suffix+'.assembling')
with temp.open('wb') as out:
 for p in sorted(pathlib.Path(folder).iterdir()):
  with p.open('rb') as inp: shutil.copyfileobj(inp,out)
with temp.open('rb') as inp: actual=hashlib.file_digest(inp,'sha256').hexdigest()
assert actual==expected,(actual,expected)
os.replace(temp,target)
print('verified',target)
'''
            print(ssh(REMOTE_PYTHON, '-c', assemble, chunk_dir, target, expected), flush=True)
        hashes[relative] = expected
    ssh(REMOTE_PYTHON, '-c', 'import pathlib,sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])',
        REMOTE + '/TEXT_LID_MODELS_READY.json', json.dumps(hashes, indent=2))
    print('Deployment complete; exact large weights verified by SHA-256.', flush=True)


if __name__ == '__main__':
    main()
