"""PROP-132 R0: 生きている側の集合と、shim の予定の module への外からの書き換えの一覧 (AST、全型)。

書き換えの型 (B2): 属性への代入・拡張代入・del / 属性の添字への代入・del / 属性への変更する method (update・pop・clear・append・extend・
setdefault・insert・remove・add・discard・popitem・sort・reverse) / setattr(M, ...) / from M import x で得た可変物の添字代入・変更 method /
os.environ・os.putenv の既知の key (P120_REDIRECT・P123_* 等) の書き込み。
生きている = 本線 5 系統の起点 (棚卸し §1.2) から import (関数の中も) と .sh の呼び出しで辿れる scripts/・src/ のファイル。
出力: experiments/evidence/p132-golden/inventory.json (集計と全行)。stdout は集計だけ。
usage: .venv/bin/python scripts/refactor_inventory.py [--out experiments/evidence/p132-golden/inventory.json]
"""
import argparse, ast, glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MUT = {'update', 'pop', 'clear', 'append', 'extend', 'setdefault', 'insert', 'remove', 'add', 'discard', 'popitem', 'sort', 'reverse',
       '__setitem__', '__delitem__'}
ENV_RE = re.compile(r'^(P1\d\d_[A-Z0-9_]+|CASMI_[A-Z0-9_]+)$')

# shim の予定 (PROP §2.1 の R1・R2・R3 の列、main に在る物)
TARGETS = {
    'R1': ['p071_replay', 'p070_gate0', 'p114_spec', 'p114_map', 'p117_score', 'p119_score', 'p126_s0', 'p127_band0', 'p127_c0', 'p127_r1'],
    'R2': ['p120_fit', 'p122_fit', 'p123_fit', 'p123_v5j_spec', 'p124_v5jp_spec', 'p124_s0', 'p125_c0', 'p126_s0', 'p127_c0', 'p117_score'],
    'R3': ['p121_make_nb', 'p125_make_nb', 'p127_make_nb', 'p121_dataset', 'p125_dataset', 'p127_dataset', 'p096_nbrun', 'p112_nbrun',
           'p121_nbrun', 'p125_nbrun', 'p127_nbrun'],
}
# 本線 5 系統の起点 (棚卸し §1.2)。p128_* は worktree 128 だけなので main には無い
ROOT_PATS = ['p1{12,21,25,27,28}_{make_nb,dataset,push_chain,smoke_chain,nbrun,identity,usable,webcheck}', 'eval_panels', 'p119_score',
             'p12{5,7,8}_band*', 'p12{5,7}_rule*', 'p123_fit', 'p120_fit', 'p122_fit', 'p120_feat', 'p120_hoof', 'p12{5,7,8}_c0', 'p128_fit',
             'p128_table', 'p096_nbrun', 'p12{1,3,5,7,8}_nbrun', 'p129_g0', 'p130_*', 'p131_*']


def _brace(p):
    m = re.search(r'\{([^}]*)\}', p)
    if not m:
        return [p]
    return [q for alt in m.group(1).split(',') for q in _brace(p[:m.start()] + alt + p[m.end():])]


def files():
    fs = sorted(glob.glob(os.path.join(ROOT, 'scripts', '**', '*.py'), recursive=True))
    fs += sorted(glob.glob(os.path.join(ROOT, 'src', '**', '*.py'), recursive=True))
    return [f for f in fs if '__pycache__' not in f]


def modname(f):
    r = os.path.relpath(f, ROOT)
    if r.startswith('scripts/'):
        r = r[len('scripts/'):]
    elif r.startswith('src/'):
        r = r[len('src/'):]
    r = r[:-3].replace('/', '.')
    return r[:-len('.__init__')] if r.endswith('.__init__') else r


def parse(f):
    try:
        return ast.parse(open(f, encoding='utf-8').read(), filename=f)
    except SyntaxError:
        return None


def imports(tree):
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            out.add(n.module)
            out |= {f'{n.module}.{a.name}' for a in n.names}
    return out


def live_set(trees, mods):
    by_mod = {m: f for f, m in mods.items()}
    starts = set()
    for p in ROOT_PATS:
        for q in _brace(p):
            starts |= {f for f in mods if re.fullmatch(q.replace('*', '.*'), mods[f])}
    sh = {}
    for s in glob.glob(os.path.join(ROOT, 'scripts', '*.sh')):
        txt = open(s, encoding='utf-8', errors='ignore').read()
        sh[s] = {by_mod[m] for m in re.findall(r'scripts/([A-Za-z0-9_]+)\.py', txt) if m in by_mod}
    for s in list(sh):
        if any(re.fullmatch(q.replace('*', '.*'), os.path.basename(s)[:-3]) for p in ROOT_PATS for q in _brace(p)):
            starts |= sh[s]
    seen, todo = set(), list(starts)
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        t = trees.get(f)
        if t is None:
            continue
        for name in imports(t):
            for cand in (name, name.rsplit('.', 1)[0]):
                if cand in by_mod and by_mod[cand] not in seen:
                    todo.append(by_mod[cand])
    return seen, starts


class Scan(ast.NodeVisitor):
    """1 ファイルの中の、対象 module への書き換え"""

    def __init__(self, targets):
        self.targets, self.rows = set(targets), []
        self.alias = {}      # 局所名 → module
        self.fromobj = {}    # 局所名 → (module, name)  from M import x

    def visit_Import(self, n):
        for a in n.names:
            if a.name in self.targets:
                self.alias[a.asname or a.name] = a.name
        self.generic_visit(n)

    def visit_ImportFrom(self, n):
        if n.module in self.targets and not n.level:
            for a in n.names:
                self.fromobj[a.asname or a.name] = (n.module, a.name)
        self.generic_visit(n)

    def _base(self, node):
        """node が M.attr[...]... の形なら (module, attr)。from の名前 x[...] なら (module, name)"""
        while isinstance(node, (ast.Subscript, ast.Attribute)):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in self.alias:
                return self.alias[node.value.id], node.attr
            node = node.value
        if isinstance(node, ast.Name) and node.id in self.fromobj:
            return self.fromobj[node.id]
        return None

    def _add(self, n, kind, tgt):
        if tgt:
            self.rows.append(dict(line=n.lineno, kind=kind, module=tgt[0], name=tgt[1], src=ast.unparse(n)[:160]))

    def _target(self, t, n, kind):
        if isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                self._target(e, n, kind)
            return
        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id in self.alias:
            self._add(n, kind + ':attr', (self.alias[t.value.id], t.attr))
        elif isinstance(t, (ast.Subscript, ast.Attribute)):
            b = self._base(t)
            if b:
                self._add(n, kind + ':item', b)

    def visit_Assign(self, n):
        for t in n.targets:
            self._target(t, n, 'assign')
            self._env(t, n)
        self.generic_visit(n)

    def visit_AugAssign(self, n):
        self._target(n.target, n, 'augassign'); self.generic_visit(n)

    def visit_AnnAssign(self, n):
        if n.value is not None:
            self._target(n.target, n, 'assign')
        self.generic_visit(n)

    def visit_Delete(self, n):
        for t in n.targets:
            self._target(t, n, 'del')
        self.generic_visit(n)

    def _env(self, t, n):
        if isinstance(t, ast.Subscript) and ast.unparse(t.value) in ('os.environ', 'environ'):
            k = t.slice
            if isinstance(k, ast.Constant) and isinstance(k.value, str) and ENV_RE.match(k.value):
                self.rows.append(dict(line=n.lineno, kind='env', module='(env)', name=k.value, src=ast.unparse(n)[:160]))

    def visit_Call(self, n):
        f = n.func
        if isinstance(f, ast.Name) and f.id == 'setattr' and n.args and isinstance(n.args[0], ast.Name) and n.args[0].id in self.alias:
            nm = n.args[1].value if len(n.args) > 1 and isinstance(n.args[1], ast.Constant) else '?'
            self._add(n, 'setattr', (self.alias[n.args[0].id], nm))
        if isinstance(f, ast.Attribute) and f.attr in MUT:
            b = self._base(f.value)
            if b:
                self._add(n, 'method:' + f.attr, b)
            fv = ast.unparse(f.value)
            if fv in ('os.environ', 'environ') and f.attr in ('setdefault', 'update', 'pop'):
                ks = [a.value for a in n.args[:1] if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                ks += [kw.arg for kw in n.keywords if kw.arg]
                for k in ks:
                    if ENV_RE.match(k):
                        self.rows.append(dict(line=n.lineno, kind='env', module='(env)', name=k, src=ast.unparse(n)[:160]))
        if ast.unparse(f) in ('os.putenv',) and n.args and isinstance(n.args[0], ast.Constant):
            self.rows.append(dict(line=n.lineno, kind='env', module='(env)', name=n.args[0].value, src=ast.unparse(n)[:160]))
        self.generic_visit(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'experiments/evidence/p132-golden/inventory.json'))
    a = ap.parse_args()
    fs = files()
    trees = {f: parse(f) for f in fs}
    mods = {f: modname(f) for f in fs}
    live, starts = live_set(trees, mods)
    tg = sorted({m for v in TARGETS.values() for m in v})
    rows = []
    for f in fs:
        t = trees[f]
        if t is None or mods[f] in tg and False:
            continue
        s = Scan(tg); s.visit(t)
        for r in s.rows:
            if r['module'] == mods[f]:
                continue    # 自分の module の中は外からではない
            r['file'] = os.path.relpath(f, ROOT); r['live'] = f in live
            rows.append(r)
    # shell (.sh・.env) の export / 行頭の KEY=... (既知の env key)
    for f in sorted(glob.glob(os.path.join(ROOT, 'scripts', '*.sh')) + glob.glob(os.path.join(ROOT, 'scripts', '*.env'))):
        for i, ln in enumerate(open(f, encoding='utf-8', errors='ignore'), 1):
            for k in re.findall(r'(?:^|[\s;(])(?:export\s+)?([A-Z][A-Z0-9_]+)=', ln):
                if ENV_RE.match(k) and not ln.lstrip().startswith('#'):
                    rows.append(dict(line=i, kind='env:sh', module='(env)', name=k, src=ln.strip()[:160],
                                     file=os.path.relpath(f, ROOT), live=None))
    by = {}
    for r in rows:
        k = f"{r['module']}.{r['name']}"
        d = by.setdefault(k, dict(n=0, live=0, frozen=0, sh=0, files=set()))
        d['n'] += 1; d['live' if r['live'] else ('frozen' if r['live'] is False else 'sh')] += 1; d['files'].add(r['file'])
    by = {k: dict(v, files=sorted(v['files'])) for k, v in sorted(by.items())}
    stage_of = {m: s for s in ('R3', 'R2', 'R1') for m in TARGETS[s]}
    summ = dict(n_files=len(fs), n_live=len(live), n_starts=len(starts), n_rows=len(rows),
                n_rows_live=sum(bool(r['live']) for r in rows), n_names=len(by),
                by_kind={k: sum(r['kind'] == k for r in rows) for k in sorted({r['kind'] for r in rows})},
                by_module={m: sum(r['module'] == m for r in rows) for m in tg + ['(env)']},
                stage_of=stage_of)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(summary=summ, by_name=by, rows=rows, live=sorted(os.path.relpath(f, ROOT) for f in live)),
              open(a.out, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == '__main__':
    main()
