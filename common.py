"""Portable I/O; input paths are supplied by the reproducer."""
import hashlib
import json
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)

def rows(path):
    path = Path(path).resolve()
    result = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    assert len(result) == 2101, 'Use the complete frozen training manifest.'
    for row in result:
        p = Path(row.get('image_path', row.get('image')))
        row['image_path'] = str(p if p.is_absolute() else path.parent / p)
    assert len({str(r.get('question_id', r.get('id'))) for r in result}) == len(result)
    expected = read(Path(__file__).parent / 'training_question_ids.json')
    assert [str(r.get('question_id', r.get('id'))) for r in result] == expected, 'Training row order changed.'
    return result

def seed_for(question_id):
    return int.from_bytes(hashlib.sha256(('42|' + str(question_id) + '|0').encode()).digest()[:8], 'big') % 2**31

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def defaults():
    return dict(min_pixels=262144, max_pixels=4194304, max_prompt_length=8192)
