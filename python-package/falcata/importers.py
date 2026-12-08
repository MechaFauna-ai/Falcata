"""Import foreign gradient-boosting models into Falcata.

An imported model is an ordinary Falcata ``Booster``: it predicts through the
same code paths, serializes to the same formats (text or FALB), and can use
the GPU predictor. The point is to run one engine over models trained
anywhere.

Currently supported: XGBoost ``gbtree`` / ``dart`` models with numeric splits
(:func:`from_xgboost`) and CatBoost models over numeric features
(:func:`from_catboost`).

The conversions here are exact, not approximate, and the two places where the
engines genuinely disagree are handled explicitly rather than papered over:

* **Split comparison.** XGBoost sends a row left when ``x < threshold``;
  Falcata/LightGBM send it left when ``x <= threshold``. Converting the
  threshold to the next FLOAT32 down makes ``x <= t'`` exactly equivalent to
  ``x < t`` -- no float32 lies between them, and XGBoost compares in float32
  anyway. The step stays on the float32 grid so that single-precision
  evaluation of the converted model agrees with double-precision evaluation.
* **base_score.** XGBoost stores it in the objective's OUTPUT space (0.5 for
  ``binary:logistic``), while a tree ensemble sums raw margins. It is mapped
  back through the objective's inverse link and emitted as a constant first
  tree, so the sum is right without relying on any init-score plumbing.
  Multiclass carries one base_score PER CLASS; softmax is only shift-invariant
  under a uniform shift, so the per-class values are kept.
* **float32.** XGBoost is float32 throughout: its JSON stores the shortest
  decimal that round-trips a float32, and ``DMatrix`` truncates input data to
  float32. Thresholds and leaf values are therefore recovered THROUGH float32,
  not parsed as float64 -- otherwise a threshold lands a hair off the value
  XGBoost compares against and rows in the gap route differently.

  One consequence worth knowing: feed the converted model float64 data and it
  may route a row differently than XGBoost would with the SAME float64 data,
  because XGBoost first truncates it to float32. The converted model is the
  more faithful of the two there, but if you want identical answers, feed both
  float32 (which is what XGBoost sees anyway).
"""

import ctypes
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from .basic import Booster, _c_str
from .libpath import _LIB

__all__ = ["from_catboost", "from_xgboost"]


def _catboost_objective(raw: Dict[str, Any]) -> Tuple[str, Any]:
    """(falcata objective string, leaf transform) for a CatBoost loss."""
    info = raw.get("model_info", {}) or {}
    params = info.get("params")
    loss = ""
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except ValueError:
            params = {}
    if isinstance(params, dict):
        loss_fn = params.get("loss_function")
        if isinstance(loss_fn, dict):
            loss = str(loss_fn.get("type") or "")
        elif loss_fn is not None:
            loss = str(loss_fn)
    if loss in ("RMSE", "Quantile", "MAE", "LossFunctionChange"):
        return "regression", None
    if loss == "Logloss":
        return "binary sigmoid:1", None
    if loss == "Poisson":
        return "poisson", None
    raise ValueError(
        f"CatBoost loss_function '{loss}' is not supported by from_catboost(); "
        "supported: RMSE, MAE, Quantile, Logloss, Poisson"
    )


def _json_default(obj: Any) -> Any:
    """Serialize numpy scalars/arrays if a caller passes them inside a dict."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _encode_feature_names(
    feature_names: Optional[List[str]],
) -> Tuple[Any, int, List[bytes]]:
    """Prepare optional feature_names for the C API."""
    if feature_names is None:
        return None, -1, []
    encoded: List[bytes] = []
    for raw_name in feature_names:
        name = str(raw_name).replace(" ", "_")
        if not name or any(ch.isspace() for ch in name):
            raise ValueError("feature names must be non-empty and contain no whitespace")
        encoded.append(name.encode("utf-8"))
    if not encoded:
        return None, 0, encoded
    arr = (ctypes.c_char_p * len(encoded))(*encoded)
    return arr, len(encoded), encoded


def _as_c_json_buffer(data: Union[bytes, bytearray, memoryview]) -> Tuple[Any, int, Any]:
    """Return a ctypes char pointer, byte length, and keep-alive owner."""
    if isinstance(data, bytes):
        return ctypes.c_char_p(data), len(data), data
    if isinstance(data, bytearray):
        if not data:
            return ctypes.c_char_p(b""), 0, data
        return (ctypes.c_char * len(data)).from_buffer(data), len(data), data
    if isinstance(data, memoryview):
        if data.nbytes == 0:
            return ctypes.c_char_p(b""), 0, data
        if not data.readonly and data.c_contiguous:
            return (ctypes.c_char * data.nbytes).from_buffer(data), data.nbytes, data
        raw = data.tobytes()
        return ctypes.c_char_p(raw), len(raw), raw
    raise TypeError(f"expected bytes-like JSON buffer, got {type(data)!r}")


def _check_import_ret(ret: int) -> None:
    if ret != 0:
        err = _LIB.FLC_GetLastError()
        msg = err.decode("utf-8") if isinstance(err, bytes) else str(err)
        raise ValueError(msg)


def _load_xgboost_json_buffer(
    buf: Union[bytes, bytearray, memoryview],
    feature_names: Optional[List[str]],
) -> Booster:
    c_names, n_names, _keep_names = _encode_feature_names(feature_names)
    c_buf, buf_len, _keep_buf = _as_c_json_buffer(buf)
    out_num_iterations = ctypes.c_int(0)
    handle = ctypes.c_void_p()
    _check_import_ret(
        _LIB.FLC_BoosterCreateFromXGBoostJson(
            c_buf,
            ctypes.c_int64(buf_len),
            c_names,
            ctypes.c_int(n_names),
            ctypes.byref(out_num_iterations),
            ctypes.byref(handle),
        )
    )
    return Booster._from_handle(handle)


def _load_xgboost_json_file(
    path: Path,
    feature_names: Optional[List[str]],
) -> Booster:
    # Preserve Python's FileNotFoundError / IsADirectoryError / PermissionError semantics.
    with open(path, "rb"):
        pass
    c_names, n_names, _keep_names = _encode_feature_names(feature_names)
    out_num_iterations = ctypes.c_int(0)
    handle = ctypes.c_void_p()
    _check_import_ret(
        _LIB.FLC_BoosterCreateFromXGBoostFile(
            _c_str(str(path)),
            c_names,
            ctypes.c_int(n_names),
            ctypes.byref(out_num_iterations),
            ctypes.byref(handle),
        )
    )
    return Booster._from_handle(handle)


def _load_catboost_json_buffer(
    buf: Union[bytes, bytearray, memoryview],
    feature_names: Optional[List[str]],
) -> Booster:
    c_names, n_names, _keep_names = _encode_feature_names(feature_names)
    c_buf, buf_len, _keep_buf = _as_c_json_buffer(buf)
    out_num_iterations = ctypes.c_int(0)
    handle = ctypes.c_void_p()
    _check_import_ret(
        _LIB.FLC_BoosterCreateFromCatBoostJson(
            c_buf,
            ctypes.c_int64(buf_len),
            c_names,
            ctypes.c_int(n_names),
            ctypes.byref(out_num_iterations),
            ctypes.byref(handle),
        )
    )
    return Booster._from_handle(handle)


def _load_catboost_json_file(
    path: Path,
    feature_names: Optional[List[str]],
) -> Booster:
    with open(path, "rb"):
        pass
    c_names, n_names, _keep_names = _encode_feature_names(feature_names)
    out_num_iterations = ctypes.c_int(0)
    handle = ctypes.c_void_p()
    _check_import_ret(
        _LIB.FLC_BoosterCreateFromCatBoostFile(
            _c_str(str(path)),
            c_names,
            ctypes.c_int(n_names),
            ctypes.byref(out_num_iterations),
            ctypes.byref(handle),
        )
    )
    return Booster._from_handle(handle)


def from_xgboost(model: Any, feature_names: Optional[List[str]] = None) -> Booster:
    """Convert an XGBoost model into a Falcata :class:`Booster`.

    Parameters
    ----------
    model : xgboost.Booster, xgboost sklearn estimator, str, pathlib.Path, dict or bytes
        The model, a path to a saved model (``.json`` parses without xgboost
        installed; other formats need it), an already-parsed model dict, or
        raw UTF-8 JSON bytes.
    feature_names : list of str or None, optional (default=None)
        Names for the converted model. Defaults to the names XGBoost carries,
        or ``Column_0 ...`` when it has none.

    Returns
    -------
    booster : Booster
        A Falcata Booster predicting the same function as the source model.

    Raises
    ------
    ValueError
        If the model uses a booster, objective or feature type that cannot be
        represented exactly (``gblinear``, native categorical splits,
        multi-output trees). The conversion refuses rather than approximating.

    Notes
    -----
    Predictions match XGBoost's ``output_margin=False`` output to float32
    rounding. Verified against XGBoost for regression, binary and multiclass
    objectives, including missing values (see tests/gates/import_xgboost.py).
    For ``multi:softmax``, Falcata returns class probabilities instead of class
    labels; use ``booster.predict(data).argmax(axis=1)`` for the source labels.
    """
    if isinstance(model, dict):
        payload = json.dumps(model, default=_json_default).encode("utf-8")
        return _load_xgboost_json_buffer(payload, feature_names)
    if isinstance(model, (bytes, bytearray, memoryview)):
        return _load_xgboost_json_buffer(model, feature_names)
    if isinstance(model, (str, Path)):
        path = Path(model)
        if path.suffix.lower() == ".json":
            return _load_xgboost_json_file(path, feature_names)
        # .ubj and legacy binaries need xgboost itself to decode
        try:
            import xgboost as xgb  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                f"reading '{path.name}' needs xgboost installed (only .json can be parsed without it)"
            ) from exc
        booster = xgb.Booster()
        booster.load_model(str(path))
        return _load_xgboost_json_buffer(booster.save_raw("json"), feature_names)
    # xgboost.Booster, or an sklearn wrapper holding one
    get_booster = getattr(model, "get_booster", None)
    if callable(get_booster):
        model = get_booster()
    if hasattr(model, "save_raw"):
        return _load_xgboost_json_buffer(model.save_raw("json"), feature_names)
    raise TypeError(f"cannot read an XGBoost model from {type(model)!r}")


def from_catboost(model: Any, feature_names: Optional[List[str]] = None) -> Booster:
    """Convert a CatBoost model over numeric features into a Falcata Booster.

    Parameters
    ----------
    model : catboost model, str, pathlib.Path, dict or bytes
        A CatBoost estimator, a path to a saved model (``.json`` parses without
        catboost installed; other formats need it), a parsed model dict, or
        raw UTF-8 JSON bytes.
    feature_names : list of str or None, optional (default=None)
        Names for the converted model; defaults to CatBoost's own, else
        ``Column_0 ...``.

    Returns
    -------
    booster : Booster
        A Falcata Booster predicting the same function as the source model.

    Raises
    ------
    ValueError
        For models this cannot represent exactly: categorical/CTR features,
        multiclass, or a non-oblivious structure. It refuses rather than
        approximating.

    Notes
    -----
    CatBoost's symmetric trees are unrolled into ordinary binary trees, so the
    converted model is larger in node count but predicts identically (verified
    to ~1e-6 relative; see tests/gates/import_catboost.py).
    """
    if isinstance(model, dict):
        payload = json.dumps(model, default=_json_default).encode("utf-8")
        return _load_catboost_json_buffer(payload, feature_names)
    if isinstance(model, (bytes, bytearray, memoryview)):
        return _load_catboost_json_buffer(model, feature_names)
    if isinstance(model, (str, Path)):
        path = Path(model)
        if path.suffix.lower() == ".json":
            return _load_catboost_json_file(path, feature_names)
        try:
            import catboost  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                f"reading '{path.name}' needs catboost installed (only .json can be parsed without it)"
            ) from exc
        loaded = catboost.CatBoost()
        loaded.load_model(str(path))
        model = loaded
    if hasattr(model, "save_model"):
        import tempfile  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "model.json"
            model.save_model(str(out), format="json")
            return _load_catboost_json_file(out, feature_names)
    raise TypeError(f"cannot read a CatBoost model from {type(model)!r}")
