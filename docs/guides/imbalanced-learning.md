# Imbalanced Learning & Focal Loss

Falcata provides native CPU and CUDA support for **Focal Loss** (`objective="focal"` / `focal_gamma` / `focal_alpha`) to train high-precision classifiers on heavily skewed binary and one-vs-all tasks without falling back to Python custom objectives.

---

## Native Focal Loss (`objective="focal"`)

On imbalanced binary datasets, standard binary cross-entropy spends most of its gradient budget on easy majority negatives. Focal Loss (Lin et al., 2017) adds a modulating factor $(1 - p_t)^\gamma$ that smoothly down-weights well-classified examples so tree splits focus on hard boundary cases:

$$\mathcal{L}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t), \qquad p_t = y \cdot p + (1 - y)(1 - p)$$

where $p = \sigma(s \cdot z)$ is the sigmoid probability, $\gamma \ge 0$ (`focal_gamma`) controls how strongly easy examples are down-weighted, and $\alpha_t$ (`focal_alpha`, optional) applies class balancing ($\alpha$ for positives, $1 - \alpha$ for negatives).

### Quick Start

```python
import falcata as flc

dtrain = flc.Dataset(X_train, label=y_train)
dvalid = flc.Dataset(X_valid, label=y_valid, reference=dtrain)

params = {
    "objective": "focal",      # alias for binary with focal_gamma=2.0 & metric="binary_focal"
    "focal_gamma": 2.0,        # focusing parameter (>= 0.0; 0.0 reduces to binary logloss)
    "focal_alpha": 0.25,       # optional class balance in (0, 1); omit or <0 to disable
    "metric": ["binary_focal", "average_precision", "auc"],
    "max_depth": 6,
    "num_leaves": 63,
    "learning_rate": 0.05,
}

booster = flc.train(
    params,
    dtrain,
    num_boost_round=500,
    valid_sets=[dvalid],
    callbacks=[flc.early_stopping(50)],
)

# Standard sigmoid probabilities in (0, 1)
probs = booster.predict(X_test)
```

You can also enable Focal Loss directly on `"objective": "binary"` or `"objective": "multiclassova"` by setting `focal_gamma > 0` (and optionally `focal_alpha`):

```python
params = {
    "objective": "binary",
    "focal_gamma": 1.5,
    "metric": "binary_focal",
    "learning_rate": 0.05,
}
```

### Parameters & Aliases

| Parameter / Alias | Default | Behavior |
|---|---|---|
| `objective="focal"` (also `"binary_focal"`, `"focal_loss"`) | — | Resolves to `"binary"`, defaults `focal_gamma=2.0` (if unset), and defaults `metric="binary_focal"` (if unset). |
| `focal_gamma` | `0.0` (or `2.0` with `focal` alias) | Non-negative focusing exponent $\gamma \ge 0$. When `0.0` and `focal_alpha < 0`, Falcata runs the exact unmodified binary logloss kernels with zero overhead. |
| `focal_alpha` | `-1.0` (disabled) | Optional class-balancing factor in `(0, 1)`: positive samples receive weight `focal_alpha`, negative samples receive `1 - focal_alpha`. Cannot be combined with `is_unbalance` or `scale_pos_weight`. |
| `metric="binary_focal"` (also `"focal"`, `"focal_loss"`) | — | Native CPU and fused-sigmoid CUDA evaluation metric for Focal Loss. |

### Numerical & Training Details

- **Exact gradients & convex-safe Hessians**: Both CPU and CUDA compute exact analytical first derivatives and exact second derivatives everywhere Focal Loss is convex. In the far misclassified tail ($y_\pm s z \ll 0$) where Focal Loss is mildly concave, the Hessian smoothly floors at the focal-weighted binary cross-entropy curvature $s^2 p_t (1 - p_t)^{\gamma + 1} > 0$, preserving strictly positive split denominators and stable Newton steps without arbitrary clipping.
- **Exact initial score (`boost_from_average=True`)**: Rather than starting from the unweighted log-odds $\log(\bar{p} / (1 - \bar{p}))$, Falcata solves for the exact constant margin minimizing the Focal Loss via dynamically bracketed bisection on both CPU and CUDA (including multi-GPU NCCL).
- **Fused CUDA execution**: Quantized CUDA training uses a fused 256-thread chunk kernel (`grad_minmax_fuse`) that computes Focal gradients, Hessians, and per-chunk min/max quantization bounds in a single device pass.
- **Dynamic schedules via `reset_parameter`**: Calling `booster.reset_parameter({"focal_gamma": ...})` or `{"focal_alpha": ...}` rebuilds the active objective and evaluation metrics so you can anneal $\gamma$ during training.
- **LightGBM compatibility**: Focal-trained models use the standard sigmoid output transform and serialize as standard `objective=binary sigmoid:<s_val>` models, so they load cleanly in both `.falb` and stock LightGBM text tooling.

!!! tip "Tuning `focal_gamma` and `focal_alpha`"
    - Start with `focal_gamma=1.0` or `2.0` and `focal_alpha` unset (`-1.0`) when evaluating rank-based metrics such as PR-AUC (`average_precision`) or ROC-AUC (`auc`).
    - Increasing `focal_gamma` shifts focus toward hard examples, while setting `focal_alpha > 0.5` up-weights rare positives (and `focal_alpha < 0.5` down-weights them, as in dense object detection).
    - Remember that `focal_gamma > 0` or `focal_alpha != 0.5` shifts predicted probabilities away from the empirical class prior; evaluate ranking metrics or calibrate probabilities if calibrated risk estimates are required.
