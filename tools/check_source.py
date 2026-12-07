"""Standard-library-only source/config checks; never imports model modules."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote


def check(root):
    root = Path(root).resolve()
    errors, trees = [], {}
    local = {p.stem for p in root.glob('*.py')} | {'scfnet'}
    dependencies = {'torch', 'torchvision', 'numpy', 'PIL', 'tifffile'}
    for path in root.rglob('*.py'):
        relative = path.relative_to(root).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=relative)
            trees[relative] = tree
        except SyntaxError as exc:
            errors.append(f'Syntax: {relative}: {exc}')
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = path.parent
                for _ in range(node.level-1):
                    base = base.parent
                target = base.joinpath(*(node.module or '').split('.'))
                if node.module and not target.with_suffix('.py').is_file() and not (target/'__init__.py').is_file():
                    errors.append(f'Missing relative import: {relative}: {node.module}')
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module or '']
                for name in names:
                    top = name.split('.')[0]
                    if top in local:
                        target = root.joinpath(*name.split('.'))
                        if not target.with_suffix('.py').is_file() and not (target/'__init__.py').is_file():
                            errors.append(f'Missing local import: {relative}: {name}')
                    elif top and top not in sys.stdlib_module_names | dependencies:
                        errors.append(f'Undeclared dependency: {relative}: {name}')
    fields = set()
    for node in ast.walk(trees.get('scfnet/model.py', ast.parse(''))):
        if isinstance(node, ast.ClassDef) and node.name == 'ModelConfig':
            fields = {n.target.id for n in node.body if isinstance(n, ast.AnnAssign)}
    configs = sorted((root/'configs').glob('*.json'))+[root/'gpu_config.json']
    for path in configs:
        cfg = json.loads(path.read_text(encoding='utf-8'))
        m, d, t, v = cfg['model'], cfg['data'], cfg['training'], cfg['validation']
        if set(m)-fields:
            errors.append(f'Unknown model settings: {path.name}: {set(m)-fields}')
        if m['num_classes'] != d['num_classes'] or len(d['class_names']) != d['num_classes']:
            errors.append(f'Class mismatch: {path.name}')
        if m['attention_heads'] < 1 or m['feature_dim'] % m['attention_heads'] or len(m['anchor_sizes']) != 4 or min(m['anchor_sizes']) <= 0:
            errors.append(f'Invalid model dimensions: {path.name}')
        if min(t['epochs'], t['batch_size'], t['max_scc_steps']) < 1 or d['crop_size'] < 32:
            errors.append(f'Invalid training settings: {path.name}')
        if not 0 <= t['negative_iou'] < t['positive_iou'] <= 1 or len(t['loss_weights']) != 4:
            errors.append(f'Invalid loss settings: {path.name}')
        if len(d['channels']) != 3 or min(d['scale_range']) <= 0 or d['image_scale'] <= 0:
            errors.append(f'Invalid data normalization: {path.name}')
        if v['size'] < 32 or not 0 <= v['overlap'] < v['size'] or v['score_threshold'] > v['confidence']:
            errors.append(f'Invalid prediction settings: {path.name}')
    options = set()
    for node in ast.walk(trees.get('run.py', ast.parse(''))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
            options.update(a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str))
    profile = json.loads((root/'gpu_profile.json').read_text(encoding='utf-8'))
    for name, command in profile['commands'].items():
        if not (root/command[0]).is_file():
            errors.append(f'Missing GPU command target: {name}')
        for value in command:
            if value.startswith('--') and value not in options:
                errors.append(f'Unknown GPU command option: {value}')
            if '{root}/' in value and not (root/value.split('{root}/', 1)[1]).is_file():
                errors.append(f'Missing GPU command config: {value}')
    for path in root.rglob('*'):
        if path.is_file() and path.suffix in ('.py', '.md', '.txt', '.json', '.html', '.cff'):
            value = path.read_text(encoding='utf-8-sig')
            if '\ufffd' in value or any('\u4e00' <= c <= '\u9fff' for c in value):
                errors.append(f'Unexpected CJK/replacement text: {path.relative_to(root)}')
            if path.suffix == '.json':
                json.loads(value)
            if path.suffix == '.md':
                if value.count('```') % 2:
                    errors.append(f'Unbalanced Markdown fence: {path.name}')
                for link in re.findall(r'\]\(([^)]+)\)', value):
                    if link.startswith(('http:', 'https:', '#', 'mailto:')):
                        continue
                    location = unquote(link.split('#', 1)[0].strip('<>'))
                    if location and not (path.parent/location).is_file():
                        errors.append(f'Missing documentation target: {path.name}: {link}')
    html = (root/'demo.html').read_text(encoding='utf-8')
    matched = re.search(r'<script id="paper-samples" type="application/json">(.*?)</script>', html, re.S)
    samples = json.loads(matched.group(1)) if matched else []
    if len(samples) != 2:
        errors.append('Expected two real SAR examples')
    for sample in samples:
        embedded = base64.b64decode(sample['image_url'].split(',', 1)[1], validate=True)
        target = root/sample['image']
        digest = hashlib.sha256(embedded).hexdigest()
        if not target.is_file() or digest != hashlib.sha256(target.read_bytes()).hexdigest() or digest != sample['sha256']:
            errors.append('Embedded image differs: '+sample['image'])
        if sample.get('metrics_allowed') is not False or sample.get('ground_truth_available') is not False:
            errors.append('Printed images must not imply raw ground truth or metrics')
    if '<script id="demo-payload" type="application/json">null</script>' not in html:
        errors.append('Default viewer must contain no model prediction')
    return {'python_files_parsed': len(trees), 'configs_checked': len(configs), 'gpu_commands_checked': len(profile['commands']),
            'real_examples_checked': len(samples), 'errors': errors, 'passed': not errors,
            'project_modules_imported': False, 'model_execution': False, 'gpu_execution': False}


if __name__ == '__main__':
    result = check(Path(__file__).resolve().parents[1])
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
