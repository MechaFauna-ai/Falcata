# coding: utf-8
"""Lightweight scikit-learn estimator parameter protocol mixin (zero eager sklearn import)."""

import inspect
from typing import Any, Dict, List, Optional, TypeVar

_Self = TypeVar("_Self", bound="_SklearnParamsMixin")


class _SklearnParamsMixin:
    """Duck-typed ``get_params`` / ``set_params`` / ``__sklearn_tags__`` compatible with ``sklearn.base.clone``."""

    _estimator_type: Optional[str] = None
    _is_multi_output: bool = False

    @classmethod
    def _get_param_names(cls) -> List[str]:
        init = cls.__init__
        if init is object.__init__:
            return []
        sig = inspect.signature(init)
        return sorted(
            p.name
            for p in sig.parameters.values()
            if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        )

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Get parameters for this estimator."""
        out: Dict[str, Any] = {}
        for key in self._get_param_names():
            value = getattr(self, key)
            if deep and hasattr(value, "get_params") and not isinstance(value, type):
                deep_items = value.get_params().items()
                out.update((f"{key}__{k}", val) for k, val in deep_items)
            out[key] = value
        return out

    def set_params(self: _Self, **params: Any) -> _Self:
        """Set the parameters of this estimator."""
        if not params:
            return self
        valid_params = self.get_params(deep=True)
        nested_params: Dict[str, Dict[str, Any]] = {}
        for key, value in params.items():
            key_prefix, delim, sub_key = key.partition("__")
            if key_prefix not in valid_params:
                raise ValueError(
                    f"Invalid parameter {key!r} for estimator {type(self).__name__}. "
                    f"Valid parameters are: {sorted(self._get_param_names())!r}."
                )
            if delim:
                nested_params.setdefault(key_prefix, {})[sub_key] = value
            else:
                setattr(self, key, value)
                valid_params[key] = value
        for key_prefix, sub_params in nested_params.items():
            valid_params[key_prefix].set_params(**sub_params)
        return self

    def _sklearn_estimator_type(self) -> Optional[str]:
        return self._estimator_type

    def _sklearn_multi_output(self) -> bool:
        return self._is_multi_output

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils._tags import (  # noqa: PLC0415
            ClassifierTags,
            InputTags,
            RegressorTags,
            Tags,
            TargetTags,
        )

        est_type = self._sklearn_estimator_type()
        multi_out = self._sklearn_multi_output()
        return Tags(
            estimator_type=est_type,
            target_tags=TargetTags(
                required=est_type in ("classifier", "regressor"),
                multi_output=multi_out,
                single_output=not multi_out,
            ),
            input_tags=InputTags(two_d_array=True, allow_nan=True),
            classifier_tags=ClassifierTags(multi_label=multi_out) if est_type == "classifier" else None,
            regressor_tags=RegressorTags() if est_type == "regressor" else None,
        )
