"""Bounded cache of validated artifacts, published atomically on Linux.

Builders operate in a private sibling directory. Every hit is validated; an
invalid entry is reported rather than silently rebuilt or used. The lock covers
publication and the entry bound across threads and processes sharing this root.
"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading


_ACTIVE_SCRATCH: set[Path] = set()
_ACTIVE_LOCK = threading.Lock()


class CacheCapacityError(ValueError):
    """No new specialization fits the configured cache entry bound."""


def artifact_key(descriptor):
    contents = json.dumps(descriptor, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return sha256(contents).hexdigest()


def region_cache_key(
    canonical_structure,
    ports,
    constants,
    numerical_policy,
    guard,
    distribution,
    layout,
    provider,
    toolchain,
    target_sha256,
    timing_digest,
    region_id="default",
):
    """Compute canonical SHA-256 key sensitive to all Chapter 7 structural and policy inputs."""
    return artifact_key({
        "canonical_structure": canonical_structure,
        "ports": ports,
        "constants": constants,
        "numerical_policy": numerical_policy,
        "guard": guard,
        "distribution": distribution,
        "layout": layout,
        "provider": provider,
        "toolchain": toolchain,
        "target_sha256": target_sha256,
        "timing_digest": timing_digest,
        "region_id": region_id,
    })


class ArtifactCache:
    def __init__(self, root, *, max_entries=32):
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError('max_entries must be a positive integer')
        self.root = Path(root).resolve()
        self.max_entries = max_entries
        self.root.mkdir(parents=True, exist_ok=True)

    def _index(self, directory, name):
        index = directory/name
        if not index.is_file() or not index.resolve().is_relative_to(directory):
            raise ValueError(f'missing or escaping cache index: {name}')
        return index

    @staticmethod
    def _is_abandoned_scratch(abandoned):
        if abandoned.is_symlink() or not abandoned.is_dir():
            return True
        resolved = abandoned.resolve()
        with _ACTIVE_LOCK:
            if resolved in _ACTIVE_SCRATCH:
                return False
        m = re.match(r"^\.building-(\d+)-", abandoned.name)
        if not m:
            return True
        pid = int(m.group(1))
        if pid == os.getpid():
            return True
        try:
            os.kill(pid, 0)
            return False
        except ProcessLookupError:
            return True
        except PermissionError:
            return False

    def _reclaim_abandoned_under_lock(self):
        active_other = 0
        for abandoned in self.root.glob('.building-*'):
            if self._is_abandoned_scratch(abandoned):
                if abandoned.is_symlink() or abandoned.is_file():
                    abandoned.unlink(missing_ok=True)
                elif abandoned.is_dir():
                    shutil.rmtree(abandoned, ignore_errors=True)
            else:
                active_other += 1
        return active_other

    def get_or_build(self, key, index_name, build, validate):
        if not isinstance(key, str) or not re.fullmatch('[0-9a-f]{64}', key):
            raise ValueError('cache key must be a lowercase SHA-256 digest')
        if (not isinstance(index_name, str) or not re.fullmatch('[A-Za-z0-9_][A-Za-z0-9_.-]*', index_name)
                or Path(index_name).name != index_name):
            raise ValueError('cache index must be a simple file name')
        final = self.root / key
        with (self.root / f'.lock-{key}').open('a+b') as key_lock:
            fcntl.flock(key_lock, fcntl.LOCK_EX)
            temporary = None
            resolved_temp = None
            try:
                with (self.root / '.cache.lock').open('a+b') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    active_building = self._reclaim_abandoned_under_lock()
                    if final.exists() or final.is_symlink():
                        if final.is_symlink() or not final.is_dir():
                            raise ValueError('cache entry must be an owned directory')
                        index = self._index(final, index_name)
                        validate(index)
                        return index
                    entries = sum(
                        p.is_dir() and bool(re.fullmatch('[0-9a-f]{64}', p.name))
                        for p in self.root.iterdir()
                    )
                    if entries + active_building >= self.max_entries:
                        raise CacheCapacityError(f'cache has reached its {self.max_entries}-specialization bound')
                    temporary = Path(tempfile.mkdtemp(prefix=f'.building-{os.getpid()}-', dir=self.root))
                    resolved_temp = temporary.resolve()
                    with _ACTIVE_LOCK:
                        _ACTIVE_SCRATCH.add(resolved_temp)

                build(temporary)
                index = self._index(temporary, index_name)
                validate(index)
                with (self.root / '.cache.lock').open('a+b') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    temporary.rename(final)
                return final / index_name
            finally:
                if resolved_temp is not None:
                    with _ACTIVE_LOCK:
                        _ACTIVE_SCRATCH.discard(resolved_temp)
                if temporary is not None and temporary.exists():
                    shutil.rmtree(temporary, ignore_errors=True)


class RegionCache(ArtifactCache):
    """Relocation-safe, validated region compilation cache."""


class BoundedRegionCompiler:
    """Compile independent subregions under bounded worker concurrency.

    Library API: the compiler's own pipeline does not use it. With a memory budget, every region needs an
    estimate in `memory_bytes`. The budget bounds those estimates and does not measure memory.
    """

    def __init__(self, cache, *, max_workers=4, max_memory_bytes=None):
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        if max_memory_bytes is not None and (type(max_memory_bytes) is not int or max_memory_bytes < 1):
            raise ValueError("max_memory_bytes must be a positive integer or None")
        self.cache = cache
        self.max_workers = max_workers
        self.max_memory_bytes = max_memory_bytes

    def compile_regions(self, regions, build_fn, validate_fn, *, index_name="region.json"):
        workers = min(self.max_workers, max(1, len(regions)))
        if self.max_memory_bytes is not None:
            mems = [r.get("memory_bytes") for r in regions]
            if any(type(m) is not int for m in mems):
                raise CacheCapacityError("a memory budget requires an estimate for every region")
            if any(m < 0 or m > self.max_memory_bytes for m in mems):
                raise CacheCapacityError(
                    f"region memory estimate exceeds max_memory_bytes={self.max_memory_bytes}"
                )
            concurrent_peak = sum(sorted(mems, reverse=True)[:workers])
            if concurrent_peak > self.max_memory_bytes:
                raise CacheCapacityError(
                    f"concurrent region memory {concurrent_peak} exceeds max_memory_bytes={self.max_memory_bytes}"
                )

        def _compile_one(region):
            key = region["key"] if isinstance(region, dict) and "key" in region else region_cache_key(**region)
            return self.cache.get_or_build(
                key,
                index_name,
                lambda d, r=region: build_fn(d, r),
                lambda p, r=region: validate_fn(p, r),
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_compile_one, regions))
