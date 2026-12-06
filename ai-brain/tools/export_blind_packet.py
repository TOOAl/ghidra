"""Export only the reviewer-visible part of an already frozen review packet.

Boundary checks prevent accidentally forwarding internal notes, not leakage
from earlier chats or other files. Never replaces human exposure checks.
"""
from pathlib import Path
import hashlib

START = '--- 전달할 내용 시작 ---'
END = '--- 전달할 내용 끝 ---'


def export_packet(source: Path, destination: Path):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError('separate output required')
    raw = source.read_text(encoding='utf-8')
    if raw.count(START) != 1 or raw.count(END) != 1:
        raise ValueError('exactly one pair of packet boundaries required')
    before, rest = raw.split(START, 1)
    body, after = rest.split(END, 1)
    if not body.strip() or START in body or END in body:
        raise ValueError('empty or nested packet')
    if not raw.index(START) < raw.index(END):
        raise ValueError('boundary order wrong')
    # This content check is only a narrow defense against known memo sections.
    if any(marker in body for marker in ('## 내부 관리 메모', '## 관리 메모', '검토자에게 보내지 않음')):
        raise ValueError('internal memo inside reviewer packet')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError('refuse to overwrite an existing blind packet')
    payload = body.strip() + '\n'
    destination.write_text(payload, encoding='utf-8')
    return {'sha256': hashlib.sha256(payload.encode()).hexdigest(),
            'bytes': len(payload.encode()), 'internal_notes_excluded': bool(after.strip() or before.strip())}
