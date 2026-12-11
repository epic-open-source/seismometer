.. _examples:

Example Notebooks
=================

Example notebooks are available at `Example Notebooks <https://github.com/epic-open-source/seismometer/tree/main/example-notebooks>`_.

Directory Structure
-------------------

To run the notebook, we assume the existence of the following files in the same 
directory as the notebook: configuration files and the data directory.

.. _notebook-config:

Configuration Files
~~~~~~~~~~~~~~~~~~~

The following configuration files are required to be in the same directory as the notebook:

- ``config.yml``, 
- ``usage_config.yml``,
- ``data/metadata.json``.

.. seealso::
    :ref:`config-files` for more information on configuration files.


Data
~~~~

The first code cell in the notebook downloads the example data, data dictionary and configuration files from 
`seismometer-data <https://github.com/epic-open-source/seismometer-data>`_
repository and creates the following files in the notebook directory:

- ``config.yml``,
- ``usage_config.yml``,
- ``data_dictionary.yml``,
- ``data/predictions.parquet``,
- ``data/events.parquet``,
- ``data/metadata.json``.

To use your own data, remove the first code cell and add your own configuration files and data 
following the schema mentioned above.

.. nbgallery::
    notebooks/binary-classifier/classifier_bin
