"""Typed native-stage failures and identities used by realization feedback."""


def allocation_budget(allocation):
    """A supplied physical list bounds one local system; absent lists allocate automatically."""
    if not allocation:
        return 512
    if (len(allocation) > 512 or any(type(chip) is not int or chip < 0 for chip in allocation) or
            len(set(allocation)) != len(allocation)):
        raise ValueError('stage allocation requires at most 512 distinct nonnegative integer chip IDs')
    return len(allocation)


def realized_chips(actual, allocation, mode, stage_id, *, next_chip=0):
    """Resolve one realized prefix identically for source and model-provider compilation."""
    budget = allocation_budget(allocation)
    if type(actual) is not int or not 1 <= actual <= 512:
        raise ValueError(f'stage {stage_id} has an invalid realized chip count')
    if allocation:
        if actual > budget:
            raise ValueError(f'stage {stage_id} realized {actual} chips but allocation provides {budget}')
        if mode != 'cutter' and actual != budget:
            raise ValueError(f'stage {stage_id} explicit mesh does not match its realized allocation')
        return list(allocation[:actual])
    return list(range(next_chip,next_chip+actual))


def executable_path(executable):
    """Resolve an executable without invoking it or accepting shell syntax."""
    import os
    from pathlib import Path
    import shutil

    resolved = shutil.which(os.fspath(executable))
    if resolved is None:
        raise FileNotFoundError(f'compiler tool is not executable: {executable}')
    return Path(resolved).resolve()


def file_digest(path):
    from hashlib import sha256

    digest = sha256()
    with open(path, 'rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def python_identity(package_root=None):
    """Path-independent identity of the shipped Python compiler/runtime sources."""
    from pathlib import Path
    from tspc.artifact_cache import artifact_key

    root = Path(package_root) if package_root is not None else Path(__file__).parent
    sources = {path.relative_to(root).as_posix(): file_digest(path)
               for path in root.rglob('*.py') if path.is_file()}
    if not sources:
        raise ValueError('Python compiler identity has no source files')
    return artifact_key(sources)


def sdk_identity(profile_name):
    """Bind the live SDK profile and normative assembler inputs, not their paths."""
    import os
    from pathlib import Path
    from opentsp_tools import profile, refasm
    from tspc.artifact_cache import artifact_key

    config = profile.Profile(profile_name)  # bypass profile.load's process cache
    override_root = os.environ.get('OTS_SPEC_DIR')
    override = None if not override_root else Path(override_root)/'config'/f'{config.asm_name}.json'
    return {'profile': artifact_key(config.cfg),
            'reference_assembler': file_digest(refasm.load().__file__),
            'encoding': file_digest(Path(profile.SPEC)/'isa-db'/'generated'/'encoding.json'),
            'assembler_profile': file_digest(override) if override is not None and override.is_file() else None}


class NativeCompilationError(RuntimeError):
    def __init__(self, command, returncode, stdout, stderr):
        self.command, self.returncode = tuple(map(str, command)), returncode
        self.stdout, self.stderr = stdout, stderr
        diagnostic = stderr if len(stderr) <= 3500 else (
            stderr[:2000] + '\n... diagnostic middle omitted ...\n' + stderr[-1500:])
        super().__init__(f"Command failed ({returncode}): {' '.join(self.command)}\n"
                         f'STDOUT:\n{stdout[-1500:]}\nSTDERR:\n{diagnostic}')


class StageCompilationError(RuntimeError):
    def __init__(self, stage_id, signature, cause):
        self.stage_id, self.signature, self.cause = stage_id, tuple(signature), cause
        super().__init__(f'stage {stage_id} failed native realization: {cause}')


class NoFeasiblePlacement(RuntimeError):
    """The modeled search space has no surviving candidate under its constraints."""


class RealizationFailure(RuntimeError):
    def __init__(self, message, rejections):
        self.rejections = list(rejections)
        super().__init__(message)


def stage_key(*, first_layer, end_layer, tp=1, ep=1, cp=1, dp=1, template='',
              mode='explicit', weight_banks=1, is_head=False, shared_head=False):
    """Identity within one fixed workload/profile/shape search.

    Rejection is conservative across physical placements of the same stage.
    It is scheduling feedback, not a proof that every placement is infeasible.
    Cutter mesh width is an allocation budget, not a tensor-parallel degree.
    """
    if mode == 'cutter':
        tp = ep = cp = dp = 1
    if template in ('head', 'shared_head', 'identity'):
        template = ''
    return (first_layer, end_layer, ep, tp, cp, dp, template, mode,
            weight_banks, bool(is_head), bool(shared_head))


def plan_stage_key(plan, stage, layers):
    """Use the same source/head interpretation as compositional compilation."""
    is_head = stage.get('template') == 'head'
    if stage.get('mode') == 'cutter' and 'first_layer' not in stage and not is_head:
        first, end, shared = 0, layers, True
    elif is_head:
        first, end, shared = layers, layers, False
    else:
        first, end = int(stage['first_layer']), int(stage['end_layer'])
        shared = (stage.get('template') == 'shared_head' or
                  (stage is plan['stages'][-1] and end == layers and
                   not any(s.get('template') == 'head' for s in plan['stages'])))
    mesh = next(m for m in plan['meshes'] if m['name'] == stage['mesh'])
    axes = {axis['name']: axis['size'] for axis in mesh['axes']}
    return stage_key(first_layer=first, end_layer=end, tp=axes.get('tp', 1),
                     ep=axes.get('ep', 1), cp=axes.get('cp', 1), dp=axes.get('dp', 1),
                     template=stage.get('template', ''), mode=stage.get('mode', 'explicit'),
                     weight_banks=int(plan.get('weight_banks', 1)), is_head=is_head, shared_head=shared)
