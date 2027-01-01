Features
========

This is a conceptual overview of how Falcata works. Falcata is a CUDA-native
gradient boosted decision tree library: it inherits LightGBM's
histogram-based, leaf-wise engine\ `[1] <#references>`__ and rebuilds the
training loop around batched, level-parallel GPU kernels. The first half of
this page covers what Falcata adds; the second half covers the shared engine
fundamentals. For measured numbers see the
`README <https://github.com/MechaFauna-ai/Falcata#what-makes-it-fast>`__; for
internals see ``docs/design/``.

The CUDA-Native Training Pipeline
---------------------------------

Everything below runs under ``device_type=cuda`` and is enabled by default;
each decision can be toggled individually through the execution planner (see
`The Execution Planner`_).

Hybrid Level-Batched Growth
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A classic leaf-wise learner performs one split at a time: construct
histograms, find the best split, synchronize with the host, apply, repeat.
On a GPU that loop is latency-bound -- the device idles between small
kernels. Falcata instead scores, synchronizes, and applies **whole levels of
sibling pairs in one launch each**, turning the loop throughput-bound while
producing **leaf-wise-identical trees**: while the leaf budget cannot bind,
every positive-gain frontier leaf would be split by leaf-wise growth
eventually, so batching a level changes the order of work, not the result.
In depth-limited configurations (``2^max_depth <= num_leaves + 1``) the
batched prefix is exact all the way down, except that with
``num_leaves = 2^max_depth - 1`` the last level leaves out its smallest gain
instead of the split that leaf-wise growth would reach last. In budget-limited configurations
(``num_leaves`` well below ``2^max_depth``) the *selective* grow-then-prune
mode preserves exact leaf-wise equivalence: levels are grown speculatively
and splits that global greedy ordering would not have taken are collapsed
again before they can influence the model.

Where the depth bound holds, the complete device tree (``device_tree``) runs
every level's select, apply and search on the GPU, quantized and
non-quantized, with one readback per tree; its levels are captured once as a
CUDA graph and replayed. Elsewhere a speculative single-sync pipeline
(``one_sync``) removes per-level host synchronization for the non-quantized
path.

Per-Tree Compact Column View
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With any ``feature_fraction < 1``, each tree samples a column subset -- but a
row-major bin matrix makes skipping unused columns free of nothing: unread
columns still occupy the same memory sectors. Falcata gathers only the
sampled columns into a dense per-tree compact matrix, so every level pass
reads only what the tree can use. The win scales with the excluded fraction
(on the Numerai deep regime, 2,000 trees, stochastic: 29.7x end-to-end at
``feature_fraction=0.1``, 4.25x at 0.3 and 2.33x at 0.6, with the same model
either way; 21 Oct 2026 on ``a82336d8``).

GPU-Native Dataset Construction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Dense binning, row-data build, and exclusive-feature-bundling prechecks run
on the device. CuPy arrays and anything exposing
``__cuda_array_interface__`` are ingested without a host round-trip. Row
data for low-cardinality features is packed 4-bit.

Quantized Training, Two Ways
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Gradient quantization\ `[12] <#references>`__ shrinks histogram traffic by
accumulating small integers instead of floating-point pairs. Falcata ships
two modes:

- ``quant_mode=stochastic`` -- the speed end: gradients packed into 4 bins
  with seeded stochastic rounding (unbiased in expectation).
- ``quant_mode=fixedpoint`` -- the near-lossless end: deterministic rounding
  with an internal outlier-robust gradient scale, so rare huge gradients do
  not crush the quantization range.

Bin counts default to 4 and 64 respectively; stochastic raises itself to 16
(64 for constant-hessian objectives) on datasets of at least 100k rows whose
expected leaves hold fewer than 4,096 rows (not for multiclass or
>=50:1-imbalanced binary). Both can be overridden with ``quant_bins``. Both
modes are bit-reproducible run to run (integer histograms, whose sums do not
depend on order); ``quant_mode=none`` is full precision. By default its
histograms take whichever construct is expected to be faster for the
training's shape and precision (plan key ``nonquant_hist_cost``, a measured
cost rule): the float-atomic kernels or the fixed-point construct, so its
models can differ in the last bits from run to run. Run-to-run identity on the
non-quantized path is opt-in: ``deterministic=true`` with ``quant_mode=none`` or
``use_quantized_grad=false`` (or ``cuda_plan=auto,nonquant_deterministic:on``)
always takes the deterministic constructs. ``cuda_precision=fp32`` uses single-precision
split-gain math and, where the float-atomic kernels run, float histograms that
halve global-histogram bandwidth (quality-gated, not bit-identical); with the
fixed-point construct they stay fp64.

.. _The Execution Planner:

The Execution Planner
~~~~~~~~~~~~~~~~~~~~~

Every shape-conditional kernel choice above is resolved once from the data
and parameters by ``cuda_plan=auto`` -- not from environment variables or
hidden heuristics scattered through the code. Each decision is bit-identical
except where the ``cuda_plan`` parameter documents otherwise (``robust_scale``,
``nonquant_deterministic``, ``nonquant_hist_cost``), enforced by local GPU regression
gates that flip every key and require identical models (non-quantized cells
with the deterministic histograms on), and individually
overridable, e.g.
``cuda_plan=auto,hybrid:off,row_batch:off``, which also makes every
feature's contribution measurable by leave-one-out ablation.

GPU Inference
~~~~~~~~~~~~~

``Booster.predict()`` scores dense rows with Falcata's own CUDA or Apple Silicon
Metal GPU predictor; device arrays (and ``MTLBuffer`` objects on macOS) stay on
the device end to end, with fast pairwise/SIMD summation by default (within
~1e-13 rounding of CPU on CUDA) and ``deterministic=True`` tree-order summation
for bit-identical CPU parity (the default when host NumPy arrays auto-route to
GPU). See the README's `GPU inference section
<https://github.com/MechaFauna-ai/Falcata#gpu-inference>`__ and
``docs/guides/apple-silicon-metal.md``.

Apple Silicon Metal Backend
~~~~~~~~~~~~~~~~~~~~~~~~~~~

On Apple Silicon Macs (M1 or newer, ``USE_METAL=ON`` by default with Apple Clang),
``device_type=metal`` and ``device=metal`` run native Unified Memory (UMA) Metal
training and inference with shared-memory buffers and zero offline shader
toolchain dependencies. Supported capabilities include single-command-buffer
complete and selective device trees, ``quant_mode`` (``none``, ``fixedpoint``,
``stochastic``), concurrent multiclass and Random Forest trainers, oblivious and
vector-leaf/SketchBoost trees, sparse CSR and 1-bit/2-bit packed columns,
ultra-wide ``p >> n`` omics trees (``MetalWideTreeLearner``), batched ensembles,
native Metal TreeSHAP, PyTorch MPS and zero-copy ``MTLBuffer`` inference, exact
Tomek Links, and standalone Metal estimators (``FalcataRandomForestRegressor`` /
``FalcataRandomForestClassifier``, ``FalcataExtraTreesRegressor`` /
``FalcataExtraTreesClassifier``, ``falcata.ranger``,
``RandomSurvivalForest``, ``IsolationForest``,
``CausalForest``, EBM, ``CatSetForest``, ``many_target_importance``, and
``partial_dependence``). Set ``FALCATA_METAL_BINARY_ARCHIVE=1`` (or
``FALCATA_METAL_CACHE_DIR``) for persistent on-disk pipeline caching.

The legacy OpenCL backend inherited from upstream LightGBM\ `[11] <#references>`__
has been removed; ``device_type=gpu`` now warns and runs as ``device_type=cuda``.

Shared Engine Fundamentals
--------------------------

The sections below describe the engine Falcata inherits from the LightGBM
lineage. Most of it applies to CPU and CUDA training alike, with two
exceptions:

- **Sparse optimization** is CPU-only. Under ``device_type=cuda``,
  ``is_enable_sparse`` is forced to ``false``.
- **Distributed learning** (``tree_learner=data`` / ``voting``) is CPU-only.
  CUDA training runs on a single machine; scale out across GPUs in that
  machine with ``num_gpu`` and an NCCL-enabled build instead.

Optimization in Speed and Memory Usage
--------------------------------------

Many boosting tools use pre-sort-based algorithms\ `[2, 3] <#references>`__ (e.g. default algorithm in xgboost) for decision tree learning. It is a simple solution, but not easy to optimize.

Falcata uses histogram-based algorithms\ `[4, 5, 6] <#references>`__, which bucket continuous feature (attribute) values into discrete bins. This speeds up training and reduces memory usage. Advantages of histogram-based algorithms include the following:

-  **Reduced cost of calculating the gain for each split**

   -  Pre-sort-based algorithms have time complexity ``O(#data)``

   -  Computing the histogram has time complexity ``O(#data)``, but this involves only a fast sum-up operation. Once the histogram is constructed, a histogram-based algorithm has time complexity ``O(#bins)``, and ``#bins`` is far smaller than ``#data``.

-  **Use histogram subtraction for further speedup**

   -  To get one leaf's histograms in a binary tree, use the histogram subtraction of its parent and its neighbor

   -  So it needs to construct histograms for only one leaf (with smaller ``#data`` than its neighbor). It then can get histograms of its neighbor by histogram subtraction with small cost (``O(#bins)``)

-  **Reduce memory usage**

   -  Replaces continuous values with discrete bins. If ``#bins`` is small, can use small data type, e.g. uint8\_t, to store training data

   -  No need to store additional information for pre-sorting feature values

-  **Reduce communication cost for distributed learning**

Sparse Optimization
-------------------

-  Need only ``O(2 * #non_zero_data)`` to construct histogram for sparse features

Optimization in Accuracy
------------------------

Leaf-wise (Best-first) Tree Growth
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Most decision tree learning algorithms grow trees by level (depth)-wise, like the following image:

.. image:: ./_static/images/level-wise.png
   :align: center
   :alt: A diagram depicting level wise tree growth in which the best possible node is split one level down. The strategy results in a symmetric tree, where every node in a level has child nodes resulting in an additional layer of depth.

Falcata grows trees leaf-wise (best-first)\ `[7] <#references>`__. It will choose the leaf with max delta loss to grow.
Holding ``#leaf`` fixed, leaf-wise algorithms tend to achieve lower loss than level-wise algorithms.

Leaf-wise may cause over-fitting when ``#data`` is small, so Falcata includes the ``max_depth`` parameter to limit tree depth. However, trees still grow leaf-wise even when ``max_depth`` is specified.

.. image:: ./_static/images/leaf-wise.png
   :align: center
   :alt: A diagram depicting leaf wise tree growth in which only the node with the highest loss change is split and not bother with the rest of the nodes in the same level. This results in an asymmetrical tree where subsequent splitting is happening only on one side of the tree.

Optimal Split for Categorical Features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

It is common to represent categorical features with one-hot encoding, but this approach is suboptimal for tree learners. Particularly for high-cardinality categorical features, a tree built on one-hot features tends to be unbalanced and needs to grow very deep to achieve good accuracy.

Instead of one-hot encoding, the optimal solution is to split on a categorical feature by partitioning its categories into 2 subsets. If the feature has ``k`` categories, there are ``2^(k-1) - 1`` possible partitions.
But there is an efficient solution for regression trees\ `[8] <#references>`__. It needs about ``O(k * log(k))`` to find the optimal partition.

The basic idea is to sort the categories according to the training objective at each split.
More specifically, Falcata sorts the histogram (for a categorical feature) according to its accumulated values (``sum_gradient / sum_hessian``) and then finds the best split on the sorted histogram.

Optimization in Network Communication
-------------------------------------

It only needs to use some collective communication algorithms, like "All reduce", "All gather" and "Reduce scatter", in distributed learning of Falcata.
Falcata implements state-of-the-art algorithms\ `[9] <#references>`__.
These collective communication algorithms can provide much better performance than point-to-point communication.

.. _Optimization in Parallel Learning:

Optimization in Distributed Learning
------------------------------------

Falcata provides the following distributed learning algorithms.

Feature Parallel
~~~~~~~~~~~~~~~~

Traditional Algorithm
^^^^^^^^^^^^^^^^^^^^^

Feature parallel aims to parallelize the "Find Best Split" in the decision tree. The procedure of traditional feature parallel is:

1. Partition data vertically (different machines have different feature set).

2. Workers find local best split point {feature, threshold} on local feature set.

3. Communicate local best splits with each other and get the best one.

4. Worker with best split to perform split, then send the split result of data to other workers.

5. Other workers split data according to received data.

The shortcomings of traditional feature parallel:

-  Has computation overhead, since it cannot speed up "split", whose time complexity is ``O(#data)``.
   Thus, feature parallel cannot speed up well when ``#data`` is large.

-  Need communication of split result, which costs about ``O(#data / 8)`` (one bit for one data).

Feature Parallel in Falcata
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Since feature parallel cannot speed up well when ``#data`` is large, we make a little change: instead of partitioning data vertically, every worker holds the full data.
Thus, Falcata doesn't need to communicate for split result of data since every worker knows how to split data.
And ``#data`` won't be larger, so it is reasonable to hold the full data in every machine.

The procedure of feature parallel in Falcata:

1. Workers find local best split point {feature, threshold} on local feature set.

2. Communicate local best splits with each other and get the best one.

3. Perform best split.

However, this feature parallel algorithm still suffers from computation overhead for "split" when ``#data`` is large.
So it will be better to use data parallel when ``#data`` is large.

Data Parallel
~~~~~~~~~~~~~

Traditional Algorithm
^^^^^^^^^^^^^^^^^^^^^

Data parallel aims to parallelize the whole decision learning. The procedure of data parallel is:

1. Partition data horizontally.

2. Workers use local data to construct local histograms.

3. Merge global histograms from all local histograms.

4. Find best split from merged global histograms, then perform splits.

The shortcomings of traditional data parallel:

-  High communication cost.
   If using point-to-point communication algorithm, communication cost for one machine is about ``O(#machine * #feature * #bin)``.
   If using collective communication algorithm (e.g. "All Reduce"), communication cost is about ``O(2 * #feature * #bin)`` (check cost of "All Reduce" in chapter 4.5 at `[9] <#references>`__).

Data Parallel in Falcata
^^^^^^^^^^^^^^^^^^^^^^^^^

We reduce communication cost of data parallel in Falcata:

1. Instead of "Merge global histograms from all local histograms", Falcata uses "Reduce Scatter" to merge histograms of different (non-overlapping) features for different workers.
   Then workers find the local best split on local merged histograms and sync up the global best split.

2. As aforementioned, Falcata uses histogram subtraction to speed up training.
   Based on this, we can communicate histograms only for one leaf, and get its neighbor's histograms by subtraction as well.

All things considered, data parallel in Falcata has time complexity ``O(0.5 * #feature * #bin)``.

Voting Parallel
~~~~~~~~~~~~~~~

Voting parallel further reduces the communication cost in `Data Parallel <#data-parallel>`__ to constant cost.
It uses two-stage voting to reduce the communication cost of feature histograms\ `[10] <#references>`__.

Applications and Metrics
------------------------

Falcata supports the following applications:

-  regression, the objective function is L2 loss

-  binary classification, the objective function is logloss

-  multi classification

-  cross-entropy, the objective function is logloss and supports training on non-binary labels

-  LambdaRank, the objective function is LambdaRank with NDCG

Falcata supports the following metrics:

-  L1 loss

-  L2 loss

-  Log loss

-  Classification error rate

-  AUC

-  NDCG

-  MAP

-  Multi-class log loss

-  Multi-class error rate

-  AUC-mu (LightGBM 3.0.0)

-  Average precision (LightGBM 3.1.0)

-  Fair

-  Huber

-  Poisson

-  Quantile

-  MAPE

-  Kullback-Leibler

-  Gamma

-  Tweedie

For more details, please refer to `Parameters <./Parameters.rst#metric-parameters>`__.

Other Features
--------------

-  Limit ``max_depth`` of tree while grows tree leaf-wise

-  `DART <https://arxiv.org/abs/1505.01866>`__

-  L1/L2 regularization

-  Bagging

-  Column (feature) sub-sample

-  Continued train with input GBDT model

-  Continued train with the input score file

-  Weighted training

-  Validation metric output during training

-  Multiple validation data

-  Multiple metrics

-  Early stopping (both training and prediction)

-  Prediction for leaf index

For more details, please refer to `Parameters <./Parameters.rst>`__.

References
----------

[1] Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, Tie-Yan Liu. "`LightGBM: A Highly Efficient Gradient Boosting Decision Tree`_." Advances in Neural Information Processing Systems 30 (NIPS 2017), pp. 3149-3157.

[2] Mehta, Manish, Rakesh Agrawal, and Jorma Rissanen. "SLIQ: A fast scalable classifier for data mining." International Conference on Extending Database Technology. Springer Berlin Heidelberg, 1996.

[3] Shafer, John, Rakesh Agrawal, and Manish Mehta. "SPRINT: A scalable parallel classifier for data mining." Proc. 1996 Int. Conf. Very Large Data Bases. 1996.

[4] Ranka, Sanjay, and V. Singh. "CLOUDS: A decision tree classifier for large datasets." Proceedings of the 4th Knowledge Discovery and Data Mining Conference. 1998.

[5] Machado, F. P. "Communication and memory efficient parallel decision tree construction." (2003).

[6] Li, Ping, Qiang Wu, and Christopher J. Burges. "Mcrank: Learning to rank using multiple classification and gradient boosting." Advances in Neural Information Processing Systems 20 (NIPS 2007).

[7] Shi, Haijian. "Best-first decision tree learning." Diss. The University of Waikato, 2007.

[8] Walter D. Fisher. "`On Grouping for Maximum Homogeneity`_." Journal of the American Statistical Association. Vol. 53, No. 284 (Dec., 1958), pp. 789-798.

[9] Thakur, Rajeev, Rolf Rabenseifner, and William Gropp. "`Optimization of collective communication operations in MPICH`_." International Journal of High Performance Computing Applications 19.1 (2005), pp. 49-66.

[10] Qi Meng, Guolin Ke, Taifeng Wang, Wei Chen, Qiwei Ye, Zhi-Ming Ma, Tie-Yan Liu. "`A Communication-Efficient Parallel Algorithm for Decision Tree`_." Advances in Neural Information Processing Systems 29 (NIPS 2016), pp. 1279-1287.

[11] Huan Zhang, Si Si and Cho-Jui Hsieh. "`GPU Acceleration for Large-scale Tree Boosting`_." SysML Conference, 2018.

[12] Yu Shi, Guolin Ke, Zhuoming Chen, Shuxin Zheng, Tie-Yan Liu. "`Quantized Training of Gradient Boosting Decision Trees`_." Advances in Neural Information Processing Systems 35 (NeurIPS 2022).

.. _Quantized Training of Gradient Boosting Decision Trees: https://papers.nips.cc/paper_files/paper/2022/hash/77911ed9e6e864ca1a3d165b2c3cb258-Abstract-Conference.html

.. _LightGBM\: A Highly Efficient Gradient Boosting Decision Tree: https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html

.. _On Grouping for Maximum Homogeneity: https://www.jstor.org/stable/2281952

.. _Optimization of collective communication operations in MPICH: https://www.mpich.org/2012/10/24/optimization-of-collective-communication-operations-in-mpich/

.. _A Communication-Efficient Parallel Algorithm for Decision Tree: https://proceedings.neurips.cc/paper/2016/hash/10a5ab2db37feedfdeaab192ead4ac0e-Abstract.html

.. _GPU Acceleration for Large-scale Tree Boosting: https://arxiv.org/abs/1706.08359
