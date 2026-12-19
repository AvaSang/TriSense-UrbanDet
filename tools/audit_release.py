"""Conservative source-tree hygiene gate; not a complete secret scanner."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {'.git', '.venv', '__pycache__', '.pytest_cache'}
PRIVATE = {'data', 'datasets', 'weight', 'weights', 'runs', 'outputs', 'logs', 'third_party'}
BLOCKED = {'.pth', '.pt', '.zip', '.jpg', '.jpeg', '.png', '.sqlite3', '.pem', '.key'}
PATTERNS = [r'gh' + r'p_[A-Za-z0-9]{30,}', r'github_' + r'pat_[A-Za-z0-9_]{30,}',
            r'-----BEGIN ' + r'(?:RSA |OPENSSH )?PRIVATE KEY-----',
            '/' + r'home/[A-Za-z0-9_.-]+/']


def main():
    problems = []
    checked = 0
    for p in ROOT.rglob('*'):
        rel = p.relative_to(ROOT)
        if set(rel.parts) & EXCLUDED or rel.parts[0] in PRIVATE:
            continue
        if p.is_symlink():
            problems.append(f'{rel}: symlink'); continue
        if not p.is_file():
            continue
        checked += 1
        if p.suffix in BLOCKED or p.stat().st_size > 2_000_000 or p.name.startswith('.env'):
            problems.append(f'{rel}: private/binary/large file'); continue
        try:
            content = p.read_text()
        except UnicodeDecodeError:
            problems.append(f'{rel}: unexpected binary'); continue
        if any(re.search(pattern, content) for pattern in PATTERNS):
            problems.append(f'{rel}: credential pattern or machine-specific home path')
    if problems:
        raise SystemExit('\n'.join(problems))
    print(f'PASS: {checked} source files; private input/output trees excluded')


if __name__ == '__main__':
    main()
