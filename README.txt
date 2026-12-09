README - ICT Solution Artefact
==============================

Project : Severity-Weighted Adaptive Differential Privacy (SW-ADP) for
          Hierarchical Federated Learning Intrusion Detection
Student : Satvik Talawar Malatesh (25159712)
Course  : MSc in Cloud Computing, National College of Ireland
Supervisor: Dr Giovani Estrada
Repository: https://github.com/Satviktm/swadp-severity-service

Step-by-step installation and execution instructions are in the
Configuration Manual submitted with this project. This file only
describes what is in the ZIP.


1. DATASET (NOT INCLUDED)
-------------------------
The project uses the public Edge-IIoTset dataset. As instructed, the
dataset is not included in this ZIP.

  Name    : Edge-IIoTset
  Source  : IEEE DataPort
            https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications
  Citation: Ferrag, M. A., Friha, O., Hamouda, D., Maglaras, L. and
            Janicke, H. (2022). Edge-IIoTset: A New Comprehensive Realistic
            Cyber Security Dataset of IoT and IIoT Applications for
            Centralized and Federated Learning. IEEE Access 10: 40281-40306.
            https://doi.org/10.1109/ACCESS.2022.3165809

The data preparation scripts (code/prep_full.py, code/prep_full2.py)
turn the downloaded CSV into the cleaned file used by the experiments.
Two small files exported from one real run are included so that the
cloud demo can be run without the full dataset:
  - clients_seed0.json   (real per-client attack counts, seed 0)
  - raw_updates_seed0.npy (real CNN updates from the first noisy round)


2. CONTENTS
-----------
AWS Lambda functions (cloud part)
  lambda_function.py   Severity service: severity = 1 - normalised Shannon
                       entropy of the attack mix; returns whether the client
                       adds noise (severity > tau).
  edge_function.py     Edge aggregation: size-weighted mean, clipping and
                       edge Gaussian noise.
  cloud_function.py    Cloud aggregation: size-weighted mean of the edges.
  test_severity.py     Unit tests for the severity function.

Local demos that call the deployed Lambda functions (boto3)
  three_tier.py                 Real-data client -> edge -> cloud check
                                (deployment check, report Section 5.4).
  three_tier_actual_output.txt  Saved output of three_tier.py.
  demo_client.py, demo_output.txt
                                Severity service called for 15 clients.
  three_tier_demo.py, three_tier_output.txt
                                Earlier version with simulated inputs.

Experiments (federated simulation)
  notebooks/DNN_Edgeset_IIOT.ipynb
                       Google Colab notebook that runs all experiments and
                       analysis, with outputs.
  code/                Experiment scripts. fl_prop6.py is the main (latest)
                       script; fl_prop2/4/5.py are earlier versions;
                       fl_export.py, fl_conv.py and fl_class.py are copies
                       with extra logging (export, convergence, per-class F1);
                       prep_full*.py prepare the data; analyse.py and
                       make_figure.py compute statistics and figures.
  analysis/            analysis_after_runs.py and checks.py: paired tests,
                       bootstrap intervals and the extra checks reported in
                       the Evaluation.

Results
  results_summary/     Result CSVs for every experiment (one folder per
                       setting; p_summary.csv per seed and method,
                       p_per_client.csv per client, p_probe.csv for the
                       decoupled leakage probe). These are the files the
                       tables and figures in the report were produced from.

Screenshots
  screenshots/         The edge and cloud Lambda functions in the AWS
                       console (account details masked).


3. ENVIRONMENT (summary)
------------------------
  Simulation : Google Colab, G4 GPU (NVIDIA RTX PRO 6000 Blackwell Server
               Edition), Python 3.13, PyTorch 2.14, NumPy 2.4, pandas 2.2,
               SciPy 1.16.
  Cloud      : AWS Lambda, Python 3.15 (AWS Academy Learner Lab, us-east-1, LabRole),
               called locally with boto3.
  Full details: Configuration Manual.


4. NOTES
--------
  - No AWS credentials, keys or account identifiers are stored in this
    ZIP. Lab credentials go in ~/.aws/credentials on the local machine.
  - Seeds fix the data split, partition and participation draws. GPU
    non-determinism can move 20-seed means by up to about 0.02.
