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
