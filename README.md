# SW-ADP severity service

Computes a client's severity (1 - normalised Shannon entropy of its attack-type mix) and returns whether it should add differential-privacy noise (severity > tau). Deployed as AWS Lambda functions in the AWS Academy Learner Lab (us-east-1, role LabRole). Demos run locally in VS Code and call the deployed functions with boto3.

## Files

- `lambda_function.py` - severity service (Lambda `swadp-severity-service`)
- `edge_function.py` - edge aggregation (Lambda `swadp-edge`)
- `cloud_function.py` - cloud aggregation (Lambda `swadp-cloud`)
- `test_severity.py` - unit tests (`python3 test_severity.py`)
- `demo_client.py` - calls the severity function for 15 simulated plants
- `three_tier.py` - real-data demo: client -> edge -> cloud, using `clients_seed0.json` (real attack counts) and `raw_updates_seed0.npy` (real CNN updates), both exported from the notebook
- `three_tier_demo.py`, `three_tier_output.txt` - earlier version with simulated inputs
- `three_tier_actual_output.txt`, `demo_output.txt` - saved output of the demos
- `screenshots/` - console test results and demo output (account details masked)

## Run

1. Create the three Lambda functions (Python 3.12, existing role LabRole), paste each file, and Deploy.
2. Test event for the severity function: `{"counts": {"ransomware": 900, "dos": 60, "normal": 40}, "tau": 0.6}` gives severity 0.8551, add_noise true.
3. Locally: `pip install boto3 numpy`, put the lab credentials in `~/.aws/credentials` (never in this repository), then run `python3 three_tier.py`.
4. Credentials expire with the lab session, so a new session and new credentials are needed to re-run.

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
