"""Source distribution and SDK extension checks for release tooling.

These checks establish packaging/application consistency, not execution
qualification. They stay dependency-free so the installed suite can test the
same authority used by release and project integration entry points.
"""
from hashlib import sha256
from pathlib import Path, PurePosixPath
import posixpath
import re
import shutil
import subprocess
import tarfile
import tempfile


def verify_sdist(archive):
    with tarfile.open(archive) as stream:
        members = stream.getmembers()
        roots, files = set(), {}
        for member in members:
            path = PurePosixPath(member.name)
            if (path.is_absolute() or '..' in path.parts or '.git' in path.parts or not path.parts or
                    not (member.isfile() or member.isdir())):
                raise ValueError('unsafe source distribution member')
            roots.add(path.parts[0])
            if member.isfile():
                relative = PurePosixPath(*path.parts[1:]).as_posix()
                if relative in files: raise ValueError('duplicate source distribution member')
                files[relative] = stream.extractfile(member).read()
    if len(roots) != 1:
        raise ValueError('source distribution requires one root')
    required = {'pyproject.toml', 'compiler/CMakeLists.txt', 'tests/compiler_ir_check.py', 'tools/release.sh'}
    missing = required-files.keys()
    if missing: raise ValueError('missing release inputs: '+', '.join(sorted(missing)))
    dependencies = set()
    for name, payload in files.items():
        if not (name.startswith('compiler/') and name.endswith('CMakeLists.txt')):
            continue
        parent = str(PurePosixPath(name).parent)
        for token in re.findall(r'[\s"(]([^\s"()]+\.(?:cpp|td|py|mlir))(?=[\s")])', payload.decode()):
            token = token.replace('${PROJECT_SOURCE_DIR}', 'compiler')
            if token.startswith('compiler/'):
                source = token
            elif token.startswith('${CMAKE_CURRENT_SOURCE_DIR}/'):
                source = token.replace('${CMAKE_CURRENT_SOURCE_DIR}', parent)
            elif '$' in token:
                # Generated build outputs have their own CMake dependency rules.
                continue
            else:
                source = parent+'/'+token
            source = posixpath.normpath(source)
            dependencies.add(source)
    # Check project includes even when a private header is absent from both
    # the archive and the CMake source list. Generated .inc files and SDK
    # headers are supplied by the build.
    for name, payload in files.items():
        if not name.startswith('compiler/') or not name.endswith(('.cpp', '.h', '.td')):
            continue
        for token in re.findall(r'^\s*#?\s*include\s+"([^"]+\.(?:h|td))"', payload.decode(), re.M):
            if token.startswith('tspc/'):
                dependencies.add('compiler/include/' + token)
            elif '/' not in token or token.startswith(('./', '../')):
                dependencies.add(posixpath.normpath(posixpath.join(posixpath.dirname(name), token)))
    if not any(name.endswith('.cpp') for name in dependencies):
        raise ValueError('empty native source dependency inventory')
    missing = dependencies-files.keys()
    if missing: raise ValueError('missing CMake source dependencies: '+', '.join(sorted(missing)))
    return {'passed': True, 'scope': 'sdist_literal_build_source_closure',
            'archive_sha256': sha256(Path(archive).read_bytes()).hexdigest(),
            'source_dependencies': sorted(dependencies), 'native_build_or_execution': False}



SDK_EXTENSIONS = ('opentsp-vllm-kv-dtype.patch', 'opentsp-vllm-compiled-output.patch',
                  'opentsp-device-reprogram.patch')


def apply_sdk_extensions(tree, docs):
    tree, docs = Path(tree).resolve(), Path(docs).resolve()
    patches, paths = [], set()
    for name in SDK_EXTENSIONS:
        patch = docs/name
        payload = patch.read_bytes()
        patches.append((name, patch, sha256(payload).hexdigest()))
        for filename in re.findall(r'^(?:---|\+\+\+) [ab]/(.+)$', payload.decode(), re.MULTILINE):
            path = PurePosixPath(filename)
            if path.is_absolute() or '..' in path.parts or '.git' in path.parts:
                raise ValueError('unsafe SDK patch member')
            paths.add(path)
    # Later extensions can change an earlier patch's context. Peel the
    # composition in reverse order on a private copy, then validate the entire
    # forward closure before changing the SDK. Independent reverse checks on
    # the final tree cannot establish which earlier extensions are present.
    with tempfile.TemporaryDirectory(prefix='tspc-sdk-closure-') as directory:
        staged = Path(directory)
        subprocess.run(['git', 'init', '-q', str(staged)], check=True, capture_output=True)
        for relative in paths:
            source, target = tree/relative, staged/relative
            if source.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        check = ['git', '-C', str(staged), 'apply']
        present = [False]*len(patches)
        for index in reversed(range(len(patches))):
            patch = patches[index][1]
            result = subprocess.run([*check, '--reverse', '--check', str(patch)], capture_output=True, text=True)
            if result.returncode == 0:
                subprocess.run([*check, '--reverse', str(patch)], check=True, capture_output=True, text=True)
                present[index] = True
        for _, patch, _ in patches:
            subprocess.run([*check, '--check', str(patch)], check=True, capture_output=True, text=True)
            subprocess.run([*check, str(patch)], check=True, capture_output=True, text=True)
        command = ['git', '-C', str(tree), 'apply']
        for index, (_, patch, _) in enumerate(patches):
            if not present[index]:
                subprocess.run([*command, '--check', str(patch)], check=True, capture_output=True, text=True)
                subprocess.run([*command, str(patch)], check=True, capture_output=True, text=True)
        for relative in paths:
            expected, actual = staged/relative, tree/relative
            if ((expected.read_bytes() if expected.exists() else None) !=
                    (actual.read_bytes() if actual.exists() else None)):
                raise ValueError('SDK extension closure differs from the validated composition: '+str(relative))
    applied = [{'name': name, 'sha256': digest, 'already_present': present[index]}
               for index, (name, _, digest) in enumerate(patches)]
    return {'passed': True, 'scope': 'sdk_extension_application', 'extensions': applied,
            'sdk_or_compiler_qualification': False}
