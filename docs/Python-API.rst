Python API
==========

.. currentmodule:: falcata

Data Structure API
------------------

.. autosummary::
    :toctree: pythonapi/

    Dataset
    Booster
    CVBooster
    Sequence

Training API
------------

.. autosummary::
    :toctree: pythonapi/

    train
    cv
    many_target_importance
    paired_group_bootstrap
    PairedBootstrapResult
    cross_fit_teacher

Scikit-learn API
----------------

.. autosummary::
    :toctree: pythonapi/

    FalcataModel
    FalcataClassifier
    FalcataRegressor
    FalcataRanker
    FalcataExtraTreesClassifier
    FalcataExtraTreesRegressor
    FalcataRandomForestClassifier
    FalcataRandomForestRegressor

Dask API
--------

.. versionadded:: 3.2.0

.. autosummary::
    :toctree: pythonapi/

    DaskFalcataClassifier
    DaskFalcataRegressor
    DaskFalcataRanker

Callbacks
---------

.. autosummary::
    :toctree: pythonapi/

    early_stopping
    log_evaluation
    record_evaluation
    reset_parameter

Plotting
--------

.. autosummary::
    :toctree: pythonapi/

    plot_importance
    plot_split_value_histogram
    plot_metric
    plot_tree
    create_tree_digraph

Utilities
---------

.. autosummary::
    :toctree: pythonapi/

    get_version_info
    register_logger
