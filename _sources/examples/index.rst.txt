Examples
========

This section shows how to use ``tracts`` on a real dataset. It analyzes a single population from the 1000 Genomes Project, the African Americans from Southwest US (ASW), using trio-phased local ancestry calls. The examples walk through the main steps of an analysis: the input data, the driver files, the demographic models, running the inference and reading the outputs. Below, we provide a description of the data, the preprocessing steps, links to the examples, and the demographic models considered.

.. admonition:: Reproducing the 1000 Genomes analyses of the paper
   :class: tip

   The data used in these examples are not the same as the data analyzed in the `tracts 2.0 paper <https://doi.org/10.64898/2026.12.16.773803>`_. Here, the ASW local ancestry calls are trio-phased, whereas the paper uses the population-phased local ancestry calls from the same 1000 Genomes release. The full analysis of the six admixed populations of the 1000 Genomes Project (ACB, ASW, CLM, MXL, PEL and PUR) presented in the paper is available in the folder `example/3pops_sexbiased <https://github.com/gravelLab/tracts/tree/master/example/3pops_sexbiased>`_ of the GitHub repository. Its README explains how to download the data, run the inference and produce the tables and figures.

Data
----

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Dataset description
      :link: data-description
      :link-type: ref

      Description of the local ancestry datasets used in this section (1000 Genomes Project).

   .. grid-item-card:: Data processing
      :link: data-processing
      :link-type: ref

      Preprocessing and formatting steps applied to the data.

Example analyses
----------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: ASW population
      :link: ../auto_examples/ASW/index
      :link-type: doc

      Example analyses for the ASW population.

Demographic models
------------------

The ASW examples fit three demographic models of increasing complexity, with source populations EUR, AFR and AMR (Americas). Their YAML files are in the folder ``example/documentation_examples/models`` of the repository, and are shown below.

One pulse model
^^^^^^^^^^^^^^^

Used by ``ASW_one_pulse.yaml``. The admixed population is founded :math:`t` generations ago by EUR, AMR and AFR, with no subsequent migration (file ``ppp.yaml``):

.. literalinclude:: ../../../example/documentation_examples/models/ppp.yaml
   :language: yaml

Two pulses model
^^^^^^^^^^^^^^^^

Used by ``ASW_two_pulses.yaml``. Founding pulse from EUR, AMR and AFR :math:`t_1` generations ago, followed by a second EUR pulse :math:`t_2` generations ago (file ``ppp_pxx.yaml``):

.. literalinclude:: ../../../example/documentation_examples/models/ppp_pxx.yaml
   :language: yaml

Three pulses model
^^^^^^^^^^^^^^^^^^

Used by ``ASW_three_pulses.yaml``. Founding pulse from EUR and AMR :math:`t_1` generations ago, followed by an AFR pulse :math:`t_2` generations ago and a second EUR pulse :math:`t_3` generations ago (file ``ppx_xxp_pxx.yaml``):

.. literalinclude:: ../../../example/documentation_examples/models/ppx_xxp_pxx.yaml
   :language: yaml


.. toctree::
   :hidden:

   data_description
   data_processing
   ../auto_examples/ASW/index





