# Deploying GridPulse to AWS

The API runs on **Amazon ECS Fargate** in the AWS Free plan. Everything is created by one
CloudFormation template (`aws/gridpulse-stack.yaml`) and deployed by GitHub Actions
(`.github/workflows/deploy.yml`), which signs in to AWS with OpenID Connect: no AWS keys
are stored anywhere.

```
GitHub Actions (CI passes on main)
   └─ deploy.yml ──OIDC──▶ IAM role gridpulse-github-deploy (this repo, main / production only)
        ├─ docker build + push ──▶ ECR gridpulse-api:<commit>   (scan on push, immutable tags)
        ├─ new task definition  ──▶ ECS service gridpulse-api on Fargate (0.25 vCPU, 1 GB)
        │                             ├─ API key from SSM Parameter Store (/gridpulse/api-key)
        │                             ├─ logs ──▶ CloudWatch Logs /ecs/gridpulse-api (14 days)
        │                             └─ CPU  ──▶ CloudWatch alarm gridpulse-api-high-cpu
        └─ smoke test against http://<task public IP>:8000
```

## Cost

The Free plan never bills: usage is taken from the $100 sign-up credits, and the account
closes after 6 months or when the credits run out. Rough usage while **one task runs**:

| Item | Approximate rate |
| --- | --- |
| Fargate, 0.25 vCPU + 1 GB | about $0.012 to $0.015 per hour |
| Public IPv4 address of the task | about $0.005 per hour |
| ECR storage (a few image versions share most layers) | a few cents per month |
| CloudWatch logs, one alarm, Parameter Store standard parameter | within the free allowances |

That is about $0.50 per day while running, and close to nothing when stopped. There is no
load balancer and no NAT gateway, the two items that would cost the most. **Stop the
service after each demo** (section 6).

## 1. Account, region and budget (once, Maheer)

1. Create the AWS account and choose the **Free plan**. Turn on MFA for the root user
   (account menu > Security credentials).
2. Find the account's region: open https://settings.aws.com > **Project** > **Overview** >
   **Additional info** > **Region**. Accounts with a Pakistani address are placed in
   **Asia Pacific (Sydney), `ap-southeast-2`**. Switch the console to that region (top right)
   for every step below.
3. **Budget alert (required before deploying).** Billing and Cost Management > **Budgets** >
   **Create budget** > **Monthly cost budget**, amount **$10**, your e-mail address. AWS
   adds alerts at 85% and 100%; add one at 50%. Take a screenshot of the created budget.
4. Create an IAM user for everyday console work instead of using root: IAM > **Users** >
   **Create user** `maheer-admin`, console access, attach **AdministratorAccess**, turn on MFA.
   Sign in as this user from now on.

## 2. API key (once)

1. Make a random key on your own machine:
   `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`
2. Systems Manager > **Parameter Store** > **Create parameter**:
   name `/gridpulse/api-key`, tier **Standard**, type **SecureString**, KMS key
   `alias/aws/ssm` (default), value = the key.
3. Share the key with the team privately. Never commit it, paste it in a PR, or put it in
   the report.

## 3. Infrastructure (once; CloudFormation)

1. CloudFormation > **Create stack** > **With new resources** > **Upload a template file** >
   `aws/gridpulse-stack.yaml`.
2. Stack name `gridpulse`. Keep the defaults; optionally put your e-mail in `AlertEmail`
   (confirm the subscription e-mail AWS then sends). Leave `DesiredCount` at 0.
3. Tick **I acknowledge that AWS CloudFormation might create IAM resources with custom names**
   > **Submit**. It takes about 3 to 5 minutes.
4. When the status is `CREATE_COMPLETE`, open **Outputs** and copy `DeployRoleArn`.
   Screenshot the Resources tab.

If creation fails with "provider already exists", delete the failed stack and create it
again with `CreateGitHubOidcProvider` = `false`.

## 4. Connect GitHub (once)

Repository > **Settings** > **Secrets and variables** > **Actions** > **Variables** tab >
**New repository variable**:

| Name | Value |
| --- | --- |
| `AWS_REGION` | the region from step 1 (for example `ap-southeast-2`) |
| `AWS_DEPLOY_ROLE_ARN` | `DeployRoleArn` from the stack outputs |

These are not secret: the role can only be used by this repository's main branch or its
`production` environment.

Approval gate (recommended): **Settings** > **Environments** > **New environment**
`production` > tick **Required reviewers** and add a teammate > **Save protection rules**.
Each deployment then waits for that person to click **Approve**.

## 5. Deploy

- **Automatically:** every merge to `main` runs CI; when CI succeeds, **Deploy** starts,
  waits for approval, builds the image with the model that passed the quality gate, pushes
  it to ECR, deploys it and smoke-tests the live endpoint.
- **By hand:** **Actions** > **Deploy** > **Run workflow** (branch `main`, action `deploy`,
  image tag empty).

The run's **Summary** shows the endpoint, for example `http://3.105.x.x:8000`. Test it:

```bash
curl http://<ip>:8000/health
curl -H "X-API-Key: <key>" http://<ip>:8000/model-info
curl -H "X-API-Key: <key>" -H "Content-Type: application/json" \
     -d @docker/sample_request.json http://<ip>:8000/predict
curl -i -d @docker/sample_request.json -H "Content-Type: application/json" http://<ip>:8000/predict   # 401
```

The public IP changes whenever the task is replaced (each deployment), so always take it
from the latest run's summary.

## 6. Roll back, stop, delete

- **Roll back:** Actions > Deploy > Run workflow, action `deploy`, image tag = an earlier
  7-character commit SHA (ECR > Repositories > gridpulse-api lists the tags). The service
  also rolls back by itself if a new version never becomes healthy (deployment circuit
  breaker).
- **Deploy the registry's production model (Step 15):** Actions > Deploy > Run workflow,
  action `deploy`, image tag empty, model `production`. The workflow downloads the model
  with the `production` alias from DagsHub's MLflow registry (using the `DAGSHUB_USER` and
  `DAGSHUB_TOKEN` secrets), writes its features and test metrics for `/model-info`, builds
  the image as `<commit>-v<version>` and deploys it. After a promotion, or after
  `python -m src.models.promote --rollback`, this puts the change live. Automatic deploys
  after CI keep using the DVC model. See docs/retraining.md.
- **Stop (after every demo):** Actions > Deploy > Run workflow, action `stop`. The service
  goes to 0 tasks; nothing runs and the public IP is released.
- **Delete everything (after grading):** CloudFormation > `gridpulse` > **Delete** (this also
  empties the ECR repository), then delete the `/gridpulse/api-key` parameter.

Do not change `DesiredCount` or `ImageTag` by updating the stack after deployments have
run: CloudFormation would put back its own task definition. Use the workflow's `stop` and
`deploy` actions instead.

## 7. Logs and metrics

- Logs: CloudWatch > **Log groups** > `/ecs/gridpulse-api`: one line per request with status,
  latency, rows and model version, never request data or the API key.
- Metrics: ECS > Clusters > `gridpulse` > Services > `gridpulse-api` > **Health and metrics**
  (CPU and memory).
- Alarm: CloudWatch > **Alarms** > `gridpulse-api-high-cpu` (average CPU above 80% for 10 minutes).
- Image scan: ECR > `gridpulse-api` > an image > **Vulnerabilities**.
