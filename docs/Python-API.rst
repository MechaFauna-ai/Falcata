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
    fit_many
    FitManyBinnedMatrix
    FitManyResult
    gbm_step
    GbmStepResult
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
    FalcataIsolationForest

Survival Analysis
-----------------

.. autosummary::
    :toctree: pythonapi/

    uno_concordance_index
    cox_predict_survival_function

Genotype and Packed-Bit Data
----------------------------

.. autosummary::
    :toctree: pythonapi/

    read_plink_bed
    read_plink_pgen
    dataset_from_packed_bits
    dataset_bit_widths

Gene Networks and Feature Interactions
--------------------------------------

.. autosummary::
    :toctree: pythonapi/

    grn.grnboost2
    grn.genie3
    grn.diy
    grn.region_to_gene
    irf.irf
    irf.IterativeRandomForest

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
