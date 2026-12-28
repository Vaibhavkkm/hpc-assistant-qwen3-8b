"""Tests of the pipeline without GPUs, a cluster or the network: programs are replaced by small fakes, and the training
script trains a tiny random model on the CPU. Run: uv run --no-project --with pytest,numpy,torch,transformers,accelerate pytest -q"""
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'pipeline'
SETS = {'v2': 66, 'v3': 146, 'd1': 106}


def run(cmd, home, **env):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300, env={
        **os.environ, 'HOME': str(home), 'PATH': f'{home}/fake:{os.environ["PATH"]}', **env})


def script(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


# ---- eval.sh: no result from missing answers or a judge that died ----
def gate(tmp_path, v3):
    src = re.search(r"<<'PY'.*?\n(.*?)\nPY\n", (P / 'eval.sh').read_text(), re.S)[1]
    data = tmp_path / 'clean'
    data.mkdir()
    for k, n in SETS.items():
        (data / f'{k}.jsonl').write_text('{}\n' * n)
    for j in ('judged', 'judged_gemma', 'judged_qwen', 'judged_majority'):
        (tmp_path / f'PAIRED_{j}.json').write_text(json.dumps({f'{k}/cand-vs-r27e': {
            'questions': v3 if k == 'v3' else n, 'a': 0.9, 'b': 0.8, 'diff': 0.1, 'paired_95': [0, 0.2]} for k, n in SETS.items()}))
    r = subprocess.run([sys.executable, '-', tmp_path], input=src, capture_output=True, text=True, env={**os.environ, 'EVAL_DIR': str(data)})
    return r, (tmp_path / 'RESULT.json').exists()


def test_a_complete_judge_run_gives_a_result(tmp_path):
    r, result = gate(tmp_path, 146)
    assert r.returncode == 0 and result, r.stderr


def test_an_incomplete_judge_run_gives_none(tmp_path):
    r, result = gate(tmp_path, 112)
    assert r.returncode and not result and '112 of 146' in r.stderr


# ---- answer.py ----
def answers(tmp_path, reply, before=''):
    lib = tmp_path / 'lib'
    (lib / 'distillkit').mkdir(parents=True)
    (lib / 'distillkit/__init__.py').touch()
    (lib / 'distillkit/config.py').write_text(
        'from types import SimpleNamespace as N\ndef load_config(p): return N(student=N(system_prompt="s"))\n')
    (lib / 'retrieve.py').write_text('def retrieve(q, p, f): return []\ndef with_context(q, docs): return q\n')
    (lib / 'sitecustomize.py').write_text(
        'import io, json, os, urllib.request\ndef urlopen(req, timeout=None):\n'
        '    q = json.loads(req.data)["messages"][1]["content"]\n    r = json.loads(os.environ["REPLY"]).get(q, "fine")\n'
        '    if r == "down": raise OSError("no server")\n'
        '    return io.BytesIO(json.dumps({"choices": [{"message": {"content": r}, "finish_reason": "stop"}]}).encode())\n'
        'urllib.request.urlopen = urlopen\n')
    for f in ('data/eval/eval_all_v2.jsonl', 'data/eval/eval_v3.jsonl', 'data/eval/dataset_v1/development_normal.jsonl'):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text(''.join(json.dumps({'id': f'q{i}', 'question': f'q{i}'}) + '\n' for i in range(3)))
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'v2__cand.jsonl').write_text(before)
    r = subprocess.run([sys.executable, P / 'answer.py', 'http://x/v1', 'm', out, 'cand'], cwd=tmp_path, capture_output=True, text=True,
                       env={**os.environ, 'PYTHONPATH': str(lib), 'REPLY': json.dumps(reply)})
    return r, {k: [json.loads(x) for x in (out / f'{k}__cand.jsonl').read_text().splitlines()] for k in SETS}


def test_answers_resume_after_a_kill_and_an_empty_reply_counts_as_no_answer(tmp_path):
    r, got = answers(tmp_path, {'q1': None}, before='{"id": "q0", "answer": "old"}\n{"id": "q1", "ans')
    assert r.returncode == 0, r.stderr
    assert {x['id']: x['answer'] for x in got['v2']} == {'q0': 'old', 'q1': '[no answer: empty reply]', 'q2': 'fine'}


def test_a_missing_answer_is_an_error(tmp_path):
    r, got = answers(tmp_path, {'q2': 'down'})
    assert r.returncode == 1 and len(got['v3']) == 2


# ---- finalize.sh: what gets published ----
def finalize(tmp_path, card, broken=''):
    cp, fake = tmp_path / 'cp', tmp_path / 'fake'
    b = cp / '8b/bin'
    for f in P.iterdir():
        script(b / f.name, f.read_text())
    (cp / '8b/logs').mkdir()
    (b / 'lib.sh').write_text('CP=$HOME/cp; log() { echo "$*"; }\n')
    model = cp / 'exp8b/e8_all/model'
    model.mkdir(parents=True)
    (model / 'model.safetensors').write_text('w')
    (model / 'KD_TRAIN.json').write_text(json.dumps({'student': f'{tmp_path}/cp/exp8b/e8_k2/model'}))
    run_ = cp / 'runs/e8_all_on'
    (run_ / 'answers').mkdir(parents=True)
    (run_ / 'RESULT.json').write_text(json.dumps({'mean_cand': 0.9, 'majority': {k: {'a': 0.9} for k in SETS}}))
    (cp / 'models/qwen3-8b').mkdir(parents=True)
    (cp / 'models/qwen3-8b/LICENSE').write_text('Apache License')
    script(fake / 'python', f'''#!/bin/sh
case "$1 $2" in
  convert_hf*) while [ "$1" != --outfile ]; do shift; done; echo f16 > "$2" ;;
  "-c "*) echo {card} ;;
  *) exec {sys.executable} "$@" ;;
esac
''')
    script(cp / 'llama.cpp/build/bin/llama-quantize', f'#!/bin/sh\necho half > "$2"\n[ "$3" != "{broken}" ]\n')
    script(fake / 'hf', '#!/bin/sh\n[ "$1" = upload ] && rm -rf "$HOME/hub" && cp -R "$3" "$HOME/hub"\nexit 0\n')
    script(fake / 'sleep', '#!/bin/sh\n')
    r = run(['bash', b / 'finalize.sh'], tmp_path)
    return r, tmp_path / 'hub'


def test_an_update_keeps_the_card_and_the_licence_on_hugging_face(tmp_path):
    r, hub = finalize(tmp_path, card='True')
    assert r.returncode == 0 and hub.exists(), r.stdout + r.stderr
    assert not (hub / 'README.md').exists() and not (hub / 'LICENSE').exists()
    assert sorted(x.name for x in (hub / 'gguf').iterdir()) == ['8b-Q4_K_M.gguf', '8b-Q8_0.gguf']
    for f in ('RESULTS.md', 'KD_TRAIN.json'):
        assert str(tmp_path) not in (hub / f).read_text()


def test_a_first_upload_states_the_licence_of_the_training_data(tmp_path):
    r, hub = finalize(tmp_path, card='False')
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'license: cc-by-nc-sa-4.0' in (hub / 'README.md').read_text()
    assert 'NonCommercial' in (hub / 'LICENSE').read_text()


@pytest.mark.parametrize('card, broken', [('True', 'Q4_K_M'), ('', '')])
def test_nothing_is_published_after_a_failed_step(tmp_path, card, broken):
    r, hub = finalize(tmp_path, card, broken)
    assert r.returncode and not hub.exists() and 'STOP' in r.stdout


def test_a_failed_report_does_not_replace_the_published_table(tmp_path):
    cp = tmp_path / 'cp'
    script(cp / '8b/bin/report.py', 'print("half a table"); raise SystemExit(1)')
    script(cp / 'venv/bin/activate', '')
    script(tmp_path / 'fake/hf', '#!/bin/sh\ntouch "$HOME/uploaded"\n')
    script(tmp_path / 'fake/pkill', '#!/bin/sh\n')
    script(tmp_path / 'fake/sleep', '#!/bin/sh\n')
    for d in ('logs', '8b/logs', '8b/final'):
        (cp / d).mkdir(parents=True)
    (cp / '8b/final/RESULTS.md').write_text('old table')
    r = run(['bash', '-c', f'source {P}/lib.sh; results'], tmp_path)
    assert (cp / '8b/final/RESULTS.md').read_text() == 'old table' and not (tmp_path / 'uploaded').exists(), r.stderr
    script(cp / '8b/bin/report.py', 'print("new table")')
    run(['bash', '-c', f'source {P}/lib.sh; results'], tmp_path)
    assert (cp / '8b/final/RESULTS.md').read_text() == 'new table\n' and (tmp_path / 'uploaded').exists()


# ---- teacher_gen2.py ----
def test_unfinished_files_do_not_look_like_training_data():
    for f in ('teacher_gen.py', 'teacher_gen2.py'):
        tmp = re.findall(r"tmp = f'\{out\}/([^']+)'", (P / f).read_text())
        assert tmp and not any(re.match(r'part.*\.npz$', t) for t in tmp)


# ---- train_kd.py on the CPU ----
@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    np, torch = pytest.importorskip('numpy'), pytest.importorskip('torch')
    tf = pytest.importorskip('transformers')
    from tokenizers import Tokenizer, models
    d = tmp_path_factory.mktemp('tiny')
    torch.manual_seed(0)
    tf.Qwen3ForCausalLM(tf.Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                       num_key_value_heads=1, head_dim=8, tie_word_embeddings=False)).save_pretrained(d / 'student')
    tf.PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({'a': 0, 'b': 1}, unk_token='a'))).save_pretrained(d / 'student')
    rng = np.random.default_rng(0)
    n, lp, lo = 16, 5, 4
    (d / 'data').mkdir()
    np.savez(d / 'data/part0.npz', prompt=rng.integers(0, 64, n * lp).astype(np.int32), out=rng.integers(0, 64, n * lo).astype(np.int32),
             topk_ids=rng.integers(0, 64, (n * lo, 20)).astype(np.int32), topk_lp=-rng.random((n * lo, 20)).astype(np.float16),
             prompt_off=np.arange(n + 1) * lp, out_off=np.arange(n + 1) * lo)
    return d


def train(tiny, name, **env):
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = str(s.getsockname()[1])
    # two ranks over the loopback interface; torchrun would look up the host name, which can hang on a laptop
    base = {**os.environ, 'ACCUM': '2', 'EPOCHS': '2', 'LR': '1e-2', 'OMP_NUM_THREADS': '1', 'WORLD_SIZE': '2', 'MASTER_ADDR': '127.0.0.1',
            'MASTER_PORT': port, 'GLOO_SOCKET_IFNAME': 'lo0' if sys.platform == 'darwin' else 'lo', 'CUDA_VISIBLE_DEVICES': '', **env}
    ranks = [subprocess.Popen([sys.executable, P / 'train_kd.py', tiny / 'student', tiny / 'data', tiny / name], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**base, 'RANK': str(i), 'LOCAL_RANK': str(i)}) for i in range(2)]
    try:
        got = [p.communicate(timeout=200) for p in ranks]
    finally:
        for p in ranks:
            p.kill()
    return SimpleNamespace(returncode=max(abs(p.returncode) for p in ranks), stdout=got[0][0], stderr=got[0][1] + got[1][1]), tiny / name


def weights(d):
    from safetensors.torch import load_file
    return load_file(d / 'model.safetensors')


def test_training_resumed_in_the_second_epoch_equals_an_uninterrupted_run(tiny):
    import torch
    r, full = train(tiny, 'full', CKPT_DIR=str(tiny / 'ck'), CKPT_EVERY='5')  # 2 epochs x 4 steps, checkpoint after step 5
    assert r.returncode == 0, r.stderr[-2000:]
    r, resumed = train(tiny, 'resumed', CKPT_DIR=str(tiny / 'ck'), CKPT_EVERY='100')
    assert r.returncode == 0 and 'resumed at step 5' in r.stdout, r.stderr[-2000:]
    a, b, start = weights(full), weights(resumed), weights(tiny / 'student')
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k].float(), start[k].float()) for k in a)
    r, other = train(tiny, 'other', CKPT_DIR=str(tiny / 'ck'), SEED='1')
    assert r.returncode and 'belongs to another run' in r.stderr and not other.exists()


def test_no_time_left_does_not_save_the_untrained_student(tiny):
    r, out = train(tiny, 'none', MAX_STEPS='-3')
    assert r.returncode and 'nothing to train' in r.stderr and not out.exists()
