"""Unified 3-channel plugin registry for all five After Slowly pipeline slots.

Supported plugin kinds:
- ``asr``           (:class:`~afterslowly.core.interfaces.ASRBackend`)
- ``turn_detector`` (:class:`~afterslowly.core.interfaces.TurnDetectorBackend`)
- ``tts``           (:class:`~afterslowly.core.interfaces.TTSBackend`)
- ``agent``         (:class:`~afterslowly.core.interfaces.DialogueAgent`)
- ``worker``        (:class:`~afterslowly.core.interfaces.WorkerBackend`)

Three discovery channels (zero upward imports from ``afterslowly.core``):
1. Programmatic registration via :meth:`PluginRegistry.register`.
2. Python package metadata ``importlib.metadata.entry_points`` under groups
   ``afterslowly.<kind>`` (with migration fallback ``duplex_voice.<kind>``),
   plus automatic fallback to a local source-checkout ``pyproject.toml`` when
   running in un-reinstalled editable/dev mode.
3. Direct Python import specs (``"pkg.module:ClassOrFactory"``, including
   user-space ``"connectors.my_worker:MyWorker"``).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import importlib
import importlib.metadata
import inspect
import logging
from pathlib import Path
import platform
import threading
import tomllib
from typing import Any

from afterslowly.core.interfaces import AvailabilityResult, PluginDescriptor, PluginKind

logger = logging.getLogger(__name__)

_ORIG_METADATA_ENTRY_POINTS = importlib.metadata.entry_points

PLUGIN_KINDS: tuple[PluginKind, ...] = (
    "asr",
    "turn_detector",
    "tts",
    "agent",
    "worker",
)

ENTRY_POINT_GROUPS: dict[PluginKind, str] = {
    kind: f"afterslowly.{kind}" for kind in PLUGIN_KINDS
}

LEGACY_ENTRY_POINT_GROUPS: dict[PluginKind, str] = {
    kind: f"duplex_voice.{kind}" for kind in PLUGIN_KINDS
}


class PluginRegistryError(LookupError):
    """Raised when a requested plugin cannot be resolved or instantiated."""


@dataclass(frozen=True, slots=True)
class _PyProjectEntryPoint:
    """Lightweight EntryPoint-compatible loader parsed from local ``pyproject.toml``."""

    name: str
    value: str
    group: str

    def load(self) -> Any:
        module_name, sep, attr_name = self.value.partition(":")
        module_name = module_name.strip()
        attr_name = attr_name.strip()
        if not sep or not module_name or not attr_name:
            raise PluginRegistryError(
                f"Invalid entry-point target {self.value!r} for {self.group}:{self.name}"
            )
        mod = importlib.import_module(module_name)
        target: Any = mod
        for part in attr_name.split("."):
            if not hasattr(target, part):
                raise AttributeError(
                    f"Attribute {attr_name!r} not found in module {module_name!r}"
                )
            target = getattr(target, part)
        return target


def _load_pyproject_entry_points(
    pyproject_path: Path,
) -> dict[str, list[_PyProjectEntryPoint]]:
    """Parse ``[project.entry-points]`` from a local ``pyproject.toml`` file."""
    if not pyproject_path.is_file():
        return {}
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        logger.warning(
            "Failed reading local pyproject.toml entry points from %s: %s",
            pyproject_path,
            exc,
        )
        return {}

    project = data.get("project")
    if not isinstance(project, dict):
        return {}
    raw_eps = project.get("entry-points")
    if not isinstance(raw_eps, dict):
        return {}

    grouped: dict[str, list[_PyProjectEntryPoint]] = {}
    for group_name, entries in raw_eps.items():
        if not isinstance(entries, dict):
            continue
        eps: list[_PyProjectEntryPoint] = []
        for ep_name, ep_value in entries.items():
            if isinstance(ep_name, str) and isinstance(ep_value, str):
                eps.append(
                    _PyProjectEntryPoint(
                        name=ep_name.strip(),
                        value=ep_value.strip(),
                        group=str(group_name),
                    )
                )
        if eps:
            grouped[str(group_name)] = eps
    return grouped


def current_platform_tag() -> str:
    """Return a normalized platform tag such as ``darwin-arm64`` or ``linux-x86_64``."""
    system = platform.system().strip().lower() or "unknown"
    machine = platform.machine().strip().lower() or "unknown"
    if machine in ("aarch64", "arm64"):
        machine = "arm64"
    elif machine in ("amd64", "x86_64"):
        machine = "x86_64"
    return f"{system}-{machine}"


def _platform_matches(platforms: tuple[str, ...], current: str | None = None) -> bool:
    if not platforms or "any" in platforms:
        return True
    tag = current or current_platform_tag()
    sys_only = tag.split("-", 1)[0]
    return tag in platforms or sys_only in platforms


def _invoke_factory(factory: Any, config: dict[str, Any]) -> Any:
    """Call a plugin factory or class with ``config`` if accepted, or no args if zero-arg."""
    if not callable(factory):
        raise PluginRegistryError(f"Plugin factory {factory!r} is not callable")

    if inspect.isclass(factory):
        if factory.__init__ is object.__init__:
            return factory()
        try:
            sig = inspect.signature(factory.__init__)
        except (TypeError, ValueError):
            return factory(**config) if config else factory()
        params = list(sig.parameters.values())[1:]  # drop self
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
            return factory(**config)
        accepted = [
            p
            for p in params
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        if len(accepted) == 1 and accepted[0].name == "config":
            if "config" in config and isinstance(config["config"], dict):
                return factory(config=config["config"])
            return factory(config)
        accepted_names = {p.name for p in accepted}
        filtered = {k: v for k, v in config.items() if k in accepted_names}
        return factory(**filtered)

    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(config)

    params = list(sig.parameters.values())
    if not params:
        return factory()
    if any(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for p in params
    ):
        return factory(config)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return factory(**config)
    accepted_kw = {p.name for p in params if p.kind == inspect.Parameter.KEYWORD_ONLY}
    filtered = {k: v for k, v in config.items() if k in accepted_kw}
    return factory(**filtered)


def _resolve_import_spec(kind: PluginKind, spec: str) -> PluginDescriptor:
    """Load a ``module.path:AttrName`` direct import spec into a :class:`PluginDescriptor`."""
    module_name, sep, attr_name = spec.partition(":")
    module_name = module_name.strip()
    attr_name = attr_name.strip()
    if not sep or not module_name or not attr_name:
        raise PluginRegistryError(
            f"Invalid plugin import spec {spec!r}; expected 'package.module:ClassOrFactory'."
        )
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError:
        importlib.invalidate_caches()
        try:
            mod = importlib.import_module(module_name)
        except Exception as exc:
            raise PluginRegistryError(
                f"Could not import plugin module {module_name!r} for {kind} spec {spec!r}: {exc}"
            ) from exc
    except Exception as exc:
        raise PluginRegistryError(
            f"Could not import plugin module {module_name!r} for {kind} spec {spec!r}: {exc}"
        ) from exc

    target: Any = mod
    for part in attr_name.split("."):
        if not hasattr(target, part):
            raise PluginRegistryError(
                f"Attribute {attr_name!r} not found in module {module_name!r} for {kind} spec {spec!r}."
            )
        target = getattr(target, part)

    if isinstance(target, PluginDescriptor):
        if target.kind != kind:
            raise PluginRegistryError(
                f"Plugin spec {spec!r} has kind {target.kind!r}, expected {kind!r}."
            )
        return target

    if not callable(target):
        raise PluginRegistryError(
            f"Plugin spec {spec!r} resolved to non-callable object {target!r}."
        )

    return PluginDescriptor(
        kind=kind,
        plugin_id=spec,
        display_name=getattr(target, "__name__", spec),
        factory=lambda cfg, _t=target: _invoke_factory(_t, cfg),
        platforms=("any",),
        is_available=lambda: AvailabilityResult(available=True),
    )


def _coerce_entry_point_descriptor(
    kind: PluginKind,
    ep_name: str,
    loaded: Any,
) -> PluginDescriptor:
    """Normalize a loaded entry-point target into a :class:`PluginDescriptor`.

    Accepted entry-point target forms:
    1. A :class:`PluginDescriptor` instance.
    2. A zero-argument callable returning a :class:`PluginDescriptor` (recommended
       for lazy built-in plugins in ``afterslowly.speech.plugins`` and
       ``afterslowly.runtime.plugins``).
    3. A factory callable taking ``(config: dict[str, Any]) -> Backend``.
    4. A backend class ``Backend``.
    """
    if isinstance(loaded, PluginDescriptor):
        return loaded

    if callable(loaded) and not inspect.isclass(loaded):
        try:
            sig = inspect.signature(loaded)
            params = list(sig.parameters.values())
        except (TypeError, ValueError):
            params = []

        if len(params) == 0:
            maybe_desc = loaded()
            if isinstance(maybe_desc, PluginDescriptor):
                return maybe_desc
            return PluginDescriptor(
                kind=kind,
                plugin_id=ep_name,
                display_name=ep_name,
                factory=lambda cfg, _fn=loaded: _invoke_factory(_fn, cfg),
            )

        return PluginDescriptor(
            kind=kind,
            plugin_id=ep_name,
            display_name=ep_name,
            factory=lambda cfg, _fn=loaded: _invoke_factory(_fn, cfg),
        )

    if inspect.isclass(loaded):
        return PluginDescriptor(
            kind=kind,
            plugin_id=ep_name,
            display_name=getattr(loaded, "__name__", ep_name),
            factory=lambda cfg, _cls=loaded: _invoke_factory(_cls, cfg),
        )

    raise PluginRegistryError(
        f"Entry point {ep_name!r} for {kind} resolved to unsupported object {loaded!r}."
    )


class PluginRegistry:
    """Single registry resolving programmatic, entry-point, and import-spec plugins."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._descriptors: dict[PluginKind, dict[str, PluginDescriptor]] = {
            kind: {} for kind in PLUGIN_KINDS
        }
        self._aliases: dict[PluginKind, dict[str, str]] = {
            kind: {} for kind in PLUGIN_KINDS
        }
        self._entry_points_loaded: bool = False

    def register(
        self,
        descriptor: PluginDescriptor,
        *,
        aliases: Iterable[str] = (),
        overwrite: bool = False,
    ) -> None:
        """Register a :class:`PluginDescriptor` and any declared or extra aliases."""
        if descriptor.kind not in self._descriptors:
            raise ValueError(f"Unsupported plugin kind: {descriptor.kind!r}")
        pid = descriptor.plugin_id.strip().lower()
        if not pid:
            raise ValueError("PluginDescriptor.plugin_id cannot be empty")

        with self._lock:
            slot = self._descriptors[descriptor.kind]
            if pid in slot and not overwrite:
                raise ValueError(
                    f"Plugin {descriptor.kind}:{pid!r} is already registered "
                    "(pass overwrite=True to replace)."
                )
            slot[pid] = descriptor
            alias_map = self._aliases[descriptor.kind]
            alias_map[pid] = pid
            for alias in (*descriptor.aliases, *aliases):
                cleaned = alias.strip().lower()
                if cleaned:
                    alias_map[cleaned] = pid

    def unregister(self, kind: PluginKind, plugin_id: str) -> bool:
        """Remove a registered plugin and any aliases pointing to it."""
        if kind not in self._descriptors:
            return False
        key = plugin_id.strip().lower()
        with self._lock:
            canonical = self._aliases[kind].get(key, key)
            removed = self._descriptors[kind].pop(canonical, None) is not None
            if removed:
                self._aliases[kind] = {
                    k: v for k, v in self._aliases[kind].items() if v != canonical
                }
            return removed

    def _resolve_canonical_id(self, kind: PluginKind, plugin_id: str) -> str | None:
        key = plugin_id.strip().lower()
        if not key:
            return None
        return self._aliases[kind].get(key)

    def has(self, kind: PluginKind, plugin_id: str) -> bool:
        if kind not in self._descriptors:
            return False
        with self._lock:
            return self._resolve_canonical_id(kind, plugin_id) is not None

    def get(self, kind: PluginKind, plugin_id: str) -> PluginDescriptor:
        """Look up a registered plugin descriptor by kind and ID/alias, or resolve ``mod:attr``."""
        if kind not in self._descriptors:
            raise PluginRegistryError(f"Unsupported plugin kind: {kind!r}")
        raw = (plugin_id or "").strip()
        if not raw:
            raise PluginRegistryError(f"Empty plugin_id requested for kind {kind!r}")

        with self._lock:
            canonical = self._resolve_canonical_id(kind, raw)
            if canonical is not None:
                return self._descriptors[kind][canonical]

        if ":" in raw:
            return _resolve_import_spec(kind, raw)

        with self._lock:
            known = sorted(self._descriptors[kind].keys())
        raise PluginRegistryError(
            f"Unknown {kind} plugin {raw!r}. "
            f"Available {kind} plugins: {', '.join(known) or '<none>'}."
        )

    def list(self, kind: PluginKind | None = None) -> list[PluginDescriptor]:
        """Return registered descriptors for one kind or all kinds."""
        with self._lock:
            if kind is not None:
                if kind not in self._descriptors:
                    raise ValueError(f"Unsupported plugin kind: {kind!r}")
                return list(self._descriptors[kind].values())
            items: list[PluginDescriptor] = []
            for k in PLUGIN_KINDS:
                items.extend(self._descriptors[k].values())
            return items

    def check_availability(
        self,
        kind: PluginKind,
        plugin_id: str,
    ) -> AvailabilityResult:
        """Probe whether a plugin is runnable in the current runtime environment."""
        try:
            desc = self.get(kind, plugin_id)
        except PluginRegistryError as exc:
            return AvailabilityResult(
                available=False, reason="plugin_not_found", hint=str(exc)
            )

        cur_plat = current_platform_tag()
        if not _platform_matches(desc.platforms, cur_plat):
            return AvailabilityResult(
                available=False,
                reason="unsupported_platform",
                hint=(
                    f"Plugin {desc.plugin_id!r} requires platform {desc.platforms}, "
                    f"current platform is {cur_plat!r}."
                ),
            )

        if desc.is_available is None:
            return AvailabilityResult(available=True)

        try:
            res = desc.is_available()
            if isinstance(res, AvailabilityResult):
                return res
            return AvailabilityResult(available=bool(res))
        except Exception as exc:
            logger.warning(
                "Plugin availability check failed for %s:%s: %s",
                kind,
                desc.plugin_id,
                exc,
            )
            return AvailabilityResult(
                available=False,
                reason="availability_check_error",
                hint=str(exc),
            )

    def create(
        self,
        kind: PluginKind,
        plugin_id: str,
        config: dict[str, Any] | None = None,
    ) -> Any:
        """Instantiate a backend plugin by kind and plugin ID/alias or import spec."""
        desc = self.get(kind, plugin_id)
        cfg = dict(config) if config else {}
        return desc.factory(cfg)

    def catalog(self, kind: PluginKind | None = None) -> list[dict[str, Any]]:
        """Return a JSON-serializable catalog with availability metadata for CLI/UI discovery."""
        entries: list[dict[str, Any]] = []
        for desc in self.list(kind):
            avail = self.check_availability(desc.kind, desc.plugin_id)
            entries.append(
                {
                    "kind": desc.kind,
                    "plugin_id": desc.plugin_id,
                    "display_name": desc.display_name,
                    "platforms": list(desc.platforms),
                    "available": avail.available,
                    "reason": avail.reason,
                    "hint": avail.hint,
                }
            )
        return entries

    def _register_entry_point_group(
        self,
        kind: PluginKind,
        group: str,
        eps: Iterable[Any],
    ) -> int:
        loaded_count = 0
        for ep in eps:
            try:
                loaded = ep.load()
                desc = _coerce_entry_point_descriptor(kind, ep.name, loaded)
                if desc.kind != kind:
                    logger.warning(
                        "Skipping entry point %s in %s: descriptor kind %r != %r",
                        ep.name,
                        group,
                        desc.kind,
                        kind,
                    )
                    continue
                if self.has(kind, desc.plugin_id):
                    continue
                extra_aliases = (
                    (ep.name,)
                    if ep.name.strip().lower() != desc.plugin_id.strip().lower()
                    else ()
                )
                self.register(desc, aliases=extra_aliases, overwrite=False)
                loaded_count += 1
            except Exception as exc:
                logger.warning(
                    "Failed loading plugin entry point %s (%s): %s",
                    getattr(ep, "name", repr(ep)),
                    group,
                    exc,
                )
        return loaded_count

    def discover_entry_points(
        self,
        *,
        force: bool = False,
        pyproject_path: Path | str | None = None,
    ) -> int:
        """Load built-in and third-party plugins via ``importlib.metadata.entry_points``.

        Scans ``afterslowly.<kind>`` first and ``duplex_voice.<kind>`` as a
        migration-era compatibility fallback. When running from a local source
        checkout whose installed ``.dist-info`` has not yet been refreshed, falls
        back to reading ``[project.entry-points]`` from the repository
        ``pyproject.toml``.
        """
        with self._lock:
            if self._entry_points_loaded and not force:
                return 0
            self._entry_points_loaded = True

        loaded_count = 0

        if pyproject_path is not None:
            grouped = _load_pyproject_entry_points(Path(pyproject_path))
            for groups_map in (ENTRY_POINT_GROUPS, LEGACY_ENTRY_POINT_GROUPS):
                for kind, group in groups_map.items():
                    eps = grouped.get(group, ())
                    if eps:
                        loaded_count += self._register_entry_point_group(kind, group, eps)
            return loaded_count

        found_afterslowly_metadata = False
        for groups_map, is_primary in (
            (ENTRY_POINT_GROUPS, True),
            (LEGACY_ENTRY_POINT_GROUPS, False),
        ):
            for kind, group in groups_map.items():
                try:
                    eps = list(importlib.metadata.entry_points(group=group))
                except Exception as exc:
                    logger.warning(
                        "Failed reading entry points for group %s: %s", group, exc
                    )
                    continue
                if is_primary and eps:
                    found_afterslowly_metadata = True
                if eps:
                    loaded_count += self._register_entry_point_group(kind, group, eps)

        # Editable / local source-checkout dev fallback when dist-info lacks afterslowly.* metadata.
        # Skipped when importlib.metadata.entry_points has been monkeypatched in tests.
        if (
            not found_afterslowly_metadata
            and importlib.metadata.entry_points is _ORIG_METADATA_ENTRY_POINTS
        ):
            local_pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
            if local_pyproject.is_file():
                grouped = _load_pyproject_entry_points(local_pyproject)
                for groups_map in (ENTRY_POINT_GROUPS, LEGACY_ENTRY_POINT_GROUPS):
                    for kind, group in groups_map.items():
                        eps = grouped.get(group, ())
                        if eps:
                            loaded_count += self._register_entry_point_group(
                                kind, group, eps
                            )

        return loaded_count


_DEFAULT_REGISTRY: PluginRegistry | None = None
_DEFAULT_REGISTRY_LOCK = threading.Lock()


def get_default_registry(*, discover_entry_points: bool = True) -> PluginRegistry:
    """Return the process-wide default :class:`PluginRegistry`.

    Built-in and external plugins are discovered exclusively via ``entry_points``
    so ``afterslowly.core`` remains strictly acyclic with zero upward imports.
    """
    global _DEFAULT_REGISTRY
    with _DEFAULT_REGISTRY_LOCK:
        if _DEFAULT_REGISTRY is None:
            _DEFAULT_REGISTRY = PluginRegistry()
        if discover_entry_points:
            _DEFAULT_REGISTRY.discover_entry_points()
        return _DEFAULT_REGISTRY


def reset_default_registry() -> None:
    """Reset the cached default registry (primarily for unit tests)."""
    global _DEFAULT_REGISTRY
    with _DEFAULT_REGISTRY_LOCK:
        _DEFAULT_REGISTRY = None


__all__ = [
    "ENTRY_POINT_GROUPS",
    "LEGACY_ENTRY_POINT_GROUPS",
    "PLUGIN_KINDS",
    "PluginRegistry",
    "PluginRegistryError",
    "current_platform_tag",
    "get_default_registry",
    "reset_default_registry",
]
