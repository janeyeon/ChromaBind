"""Compatibility shims so RoboLab (written for Isaac Lab 2.x) runs on Isaac Lab 3.x / Isaac Sim 6.x.

Installed once on import of robolab.core.environments. No-ops on Isaac Lab 2.x.
"""
import sys

import torch

_INSTALLED = False


def _slice_to_tensor(env, env_ids):
    if isinstance(env_ids, slice):
        return torch.arange(*env_ids.indices(env.num_envs), device=env.device, dtype=torch.int64)
    return env_ids


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        from isaaclab.managers import EventManager
    except Exception:
        return
    # Only needed on Isaac Lab >= 3 where env_ids may be a slice(None).
    # B300 (Isaac Lab 2.x): leave EventManager untouched — the wrapper used to be installed unconditionally.
    try:
        import isaaclab.utils.warp.proxy_array  # noqa: F401  (exists only on Isaac Lab >= 3)
    except Exception:
        _INSTALLED = True
        return
    orig_apply = EventManager.apply

    def apply(self, mode, env_ids=None, dt=None, global_env_step_count=None, **kw):
        if mode == "reset":
            if env_ids is None or isinstance(env_ids, slice):
                env_ids = _slice_to_tensor(self._env, env_ids if env_ids is not None else slice(None))
        return orig_apply(self, mode, env_ids=env_ids, dt=dt, global_env_step_count=global_env_step_count, **kw)

    EventManager.apply = apply

    # Isaac Lab 3.x data buffers are ProxyArray (warp-first). Its .shape/.dtype describe the *warp* array
    # (vec3f -> shape (N,B,M)), while RoboLab (and Isaac Lab 2.x code) expects the torch view (N,B,M,3).
    # Only RoboLab-side callers get the torch semantics; Isaac Lab internals are untouched.
    try:
        from isaaclab.utils.warp.proxy_array import ProxyArray

        _orig_shape = ProxyArray.shape
        _orig_dtype = ProxyArray.dtype
        _MODS = ("robolab", "policies", "opsd")

        def _shape(self):
            if sys._getframe(1).f_globals.get("__name__", "").startswith(_MODS):
                return self.torch.shape
            return _orig_shape.fget(self)

        def _dtype(self):
            if sys._getframe(1).f_globals.get("__name__", "").startswith(_MODS):
                return self.torch.dtype
            return _orig_dtype.fget(self)

        ProxyArray.shape = property(_shape)
        ProxyArray.dtype = property(_dtype)
    except Exception:  # Isaac Lab 2.x: no ProxyArray
        pass
    _INSTALLED = True


def instance_types(cls):
    """isinstance() target for an Isaac Lab asset/sensor class that works on 2.x and 3.x.

    On Isaac Lab 3.x, e.g. isaaclab.assets.Articulation is a *factory* deriving from BaseArticulation while the
    objects in the scene are backend classes (isaaclab_physx...) deriving from BaseArticulation only, so
    isinstance(obj, Articulation) is False. Accept the factory and its Base* ancestors.
    """
    out = [cls]
    out += [c for c in cls.__mro__[1:] if c.__name__.startswith("Base") and c is not object]
    return tuple(out)


_QUAT_INSTALLED = False


def _w2x(q):
    """(w, x, y, z) -> (x, y, z, w) for a length-4 sequence; anything else is returned unchanged."""
    try:
        if len(q) == 4:
            return type(q)((q[1], q[2], q[3], q[0])) if isinstance(q, (tuple, list)) else (q[1], q[2], q[3], q[0])
    except TypeError:
        pass
    return q


def install_quat():
    """Isaac Lab 3.x switched quaternions from (w,x,y,z) to (x,y,z,w). RoboLab config code is written in wxyz.

    Wrap the config classes that carry ``rot`` so that calls made *from robolab modules* are converted to xyzw.
    Calls made by Isaac Lab itself (its own configs/copies) are left alone. No-op on Isaac Lab 2.x.
    """
    global _QUAT_INSTALLED
    if _QUAT_INSTALLED:
        return
    try:
        import isaaclab.utils.warp.proxy_array  # noqa: F401  (exists only on Isaac Lab >= 3)
    except Exception:
        _QUAT_INSTALLED = True
        return
    import importlib

    targets = [
        ("isaaclab.sensors.camera", "CameraCfg", "OffsetCfg"),
        ("isaaclab.sensors", "TiledCameraCfg", "OffsetCfg"),
        ("isaaclab.assets", "AssetBaseCfg", "InitialStateCfg"),
        ("isaaclab.assets", "RigidObjectCfg", "InitialStateCfg"),
        ("isaaclab.assets", "ArticulationCfg", "InitialStateCfg"),
        ("isaaclab.sensors", "FrameTransformerCfg", "OffsetCfg"),
        ("isaaclab.sensors.frame_transformer.frame_transformer_cfg", "OffsetCfg", None),
    ]
    seen = set()
    for modname, a, b in targets:
        try:
            obj = getattr(importlib.import_module(modname), a)
            if b:
                obj = getattr(obj, b)
        except Exception:
            continue
        if id(obj) in seen or "_il3_quat_wrapped" in obj.__dict__:   # own flag only: subclasses inherit the attribute
            continue
        seen.add(id(obj))
        orig = obj.__init__

        def make(orig):
            def __init__(self, *args, **kw):
                if "rot" in kw and sys._getframe(1).f_globals.get("__name__", "").startswith("robolab"):
                    kw["rot"] = _w2x(kw["rot"])
                orig(self, *args, **kw)
            return __init__

        obj.__init__ = make(orig)
        obj._il3_quat_wrapped = True
    _QUAT_INSTALLED = True
