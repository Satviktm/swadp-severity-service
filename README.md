# SW-ADP severity service

Computes a client's severity (1 - normalised Shannon entropy of its attack-type mix) and
returns whether it should add differential-privacy noise (severity > tau).
Deployed as an AWS Lambda function in the AWS Academy Learner Lab (us-east-1, role LabRole).

## Files

- `lambda_function.py` - the Lambda handler (paste into the function and Deploy)
- `test_severity.py` - two unit tests (`python3 test_severity.py`)
- `demo_client.py` - calls the deployed function for 15 simulated plants
- `screenshots/` - console test results and the demo output

## Run

1. Create a Lambda function `swadp-severity-service` (Python 3.12, existing role LabRole), paste `lambda_function.py`, Deploy.
2. Test event: `{"counts": {"ransomware": 900, "dos": 60, "normal": 40}, "tau": 0.6}` -> severity 0.8551, add_noise true.
3. In Cloud9: `pip install boto3 numpy` then `python3 demo_client.py`.

The clients in the demo are simulated. The federated-learning experiments are in a separate script.

## Thesis experiments (SW-ADP, Edge-IIoTset)

Severity-Weighted Adaptive Differential Privacy for hierarchical federated-learning intrusion detection
(MSc Cloud Computing, NCI). A client adds local Gaussian noise only if its severity
(1 - normalised Shannon entropy of its attack mix) is above a threshold tau.

### Layout

- `lambda_function.py`, `edge_function.py`, `cloud_function.py` - the three AWS Lambda functions (severity / edge / cloud).
- `three_tier.py` - real-data three-tier demo (reads `export/`).
- `notebooks/DNN_Edgeset_IIOT.ipynb` - notebook that runs the experiments and analysis, with outputs.
- `code/` - experiment scripts: `fl_prop6.py` (main, latest), `fl_prop4.py`/`fl_prop5.py`/`fl_prop2.py` (earlier), `fl_export.py`, `fl_conv.py`, `fl_class.py` (copies with extra logging), `prep_full.py`/`prep_full2.py` (data preparation), `analyse.py`.
- `analysis/analysis_after_runs.py` - analysis of the per-class run, alpha 0.1/1.0 controls, run-to-run variation, leakage bootstrap.
- `analysis/checks.py` - four checks: data share of severe clients, uniform DP with 15 vs 30 clients, local F1, leakage CIs.
- `results_summary/` - result CSVs for every experiment (summaries and per-client files, about 2 MB).

### Reproducing

1. Open the notebook in Colab, mount Drive, put `D_full.parquet` in `thesis/data/`.
2. Run the experiment cells (arguments: `--clean none --max_rows 250000`, seeds as in the notebook).
3. Paste `analysis/analysis_after_runs.py` and `analysis/checks.py` into a cell and call the functions.

### Notes

- Seeds fix the data split, partition and participation draws. GPU runs vary: repeating the same settings moved 20-seed means by up to about 0.02.
- AWS credentials are never stored in this repository.
