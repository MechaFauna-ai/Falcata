Quick Start
===========

This is a quick start guide for Falcata CLI version.

Follow the `Installation Guide <./Installation-Guide.rst>`__ to install Falcata first.

**List of other helpful links**

-  `Parameters <./Parameters.rst>`__

-  `Parameters Tuning <./Parameters-Tuning.rst>`__

-  `Python-package Quick Start <./Python-Intro.rst>`__

-  `Python API <./Python-API.rst>`__

Training Data Format
--------------------

Falcata supports input data files with `CSV`_, `TSV`_ and `LibSVM`_ (zero-based) formats.

Files could be both with and without `headers <./Parameters.rst#header>`__.

`Label column <./Parameters.rst#label_column>`__ could be specified both by index and by name.

Some columns could be `ignored <./Parameters.rst#ignore_column>`__.

Categorical Feature Support
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Falcata can use categorical features directly (without one-hot encoding).
Upstream LightGBM's CPU experiment on `Expo data`_ showed about 8x speed-up compared with one-hot encoding; Falcata has not re-measured it.

For the setting details, please refer to the ``categorical_feature`` `parameter <./Parameters.rst#categorical_feature>`__.

Weight and Query/Group Data
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Falcata also supports weighted training, it needs an additional `weight data <./Parameters.rst#weight-data>`__.
And it needs an additional `query data <./Parameters.rst#query-data>`_ for ranking task.

Also, `weight <./Parameters.rst#weight_column>`__ and `query <./Parameters.rst#group_column>`__ data could be specified as columns in training data in the same manner as label.

Parameters Quick Look
---------------------

The parameters format is ``key1=value1 key2=value2 ...``.

Parameters can be set both in config file and command line.
If one parameter appears in both command line and config file, Falcata will use the parameter from the command line.

The most important parameters which new users should take a look at are located into `Core Parameters <./Parameters.rst#core-parameters>`__
and the top of `Learning Control Parameters <./Parameters.rst#learning-control-parameters>`__
sections of the full detailed list of `Falcata's parameters <./Parameters.rst>`__.

On CUDA builds, leaving ``device_type`` unset automatically selects
``device_type=cuda`` whenever a usable NVIDIA GPU is present; pass
``device_type=cpu`` explicitly to force the CPU code path (or
``device_type=cuda`` to require a GPU and fail fast if none is available).

Run Falcata
------------

::

    falcata config=your_config_file other_args ...

Parameters can be set both in the config file and command line, and the parameters in command line have higher priority than in the config file.
For example, the following command line will keep ``num_trees=10`` and ignore the same parameter in the config file.

::

    falcata config=train.conf num_trees=10

Examples
--------

-  `Binary Classification <https://github.com/MechaFauna-ai/Falcata/tree/master/examples/binary_classification>`__

-  `Regression <https://github.com/MechaFauna-ai/Falcata/tree/master/examples/regression>`__

-  `Lambdarank <https://github.com/MechaFauna-ai/Falcata/tree/master/examples/lambdarank>`__

-  `Distributed Learning <https://github.com/MechaFauna-ai/Falcata/tree/master/examples/parallel_learning>`__

.. _CSV: https://en.wikipedia.org/wiki/Comma-separated_values

.. _TSV: https://en.wikipedia.org/wiki/Tab-separated_values

.. _LibSVM: https://www.csie.ntu.edu.tw/~cjlin/libsvm/

.. _Expo data: https://community.amstat.org/jointscsg-section/dataexpo/dataexpo2009
