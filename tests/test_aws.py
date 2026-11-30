"""Static checks for the AWS deployment (aws/gridpulse-stack.yaml, deploy.yml).

They guard the security and cost decisions that are easy to undo by accident:
no stored AWS keys, a deploy role limited to this repository's main branch and
this one service, the API key read from SSM (never written in the template),
a read-only container, no NAT gateway or load balancer, and a service that
starts with 0 tasks.
"""
from pathlib import Path

import pytest
import yaml

from src.utils.config import PROJECT_ROOT

ROOT = Path(PROJECT_ROOT)


class CfnLoader(yaml.SafeLoader):
    """SafeLoader that understands CloudFormation's short tags (!Ref, !Sub, ...)."""


def _tag(loader, suffix, node):
    if isinstance(node, yaml.ScalarNode):
        value = loader.construct_scalar(node)
    elif isinstance(node, yaml.SequenceNode):
        value = loader.construct_sequence(node, deep=True)
    else:
        value = loader.construct_mapping(node, deep=True)
    return {suffix: value}


CfnLoader.add_multi_constructor("!", _tag)
STACK = yaml.load((ROOT / "aws" / "gridpulse-stack.yaml").read_text(), Loader=CfnLoader)
RES = STACK["Resources"]
DEPLOY_TEXT = (ROOT / ".github" / "workflows" / "deploy.yml").read_text()
DEPLOY = yaml.safe_load(DEPLOY_TEXT)


def of_type(t):
    return {k: v for k, v in RES.items() if v["Type"] == t}


def test_no_costly_or_unneeded_network_pieces():
    types = {v["Type"] for v in RES.values()}
    assert "AWS::EC2::NatGateway" not in types
    assert not any(t.startswith("AWS::ElasticLoadBalancing") for t in types)
    assert STACK["Parameters"]["DesiredCount"]["Default"] == 0


def test_security_group_opens_only_the_api_port():
    (sg,) = of_type("AWS::EC2::SecurityGroup").values()
    ingress = sg["Properties"]["SecurityGroupIngress"]
    assert [(r["FromPort"], r["ToPort"]) for r in ingress] == [(8000, 8000)]
    assert all(r["FromPort"] == 443 for r in sg["Properties"]["SecurityGroupEgress"])


def test_container_is_read_only_and_gets_the_key_from_ssm():
    task = RES["TaskDefinition"]["Properties"]
    (c,) = task["ContainerDefinitions"]
    assert c["ReadonlyRootFilesystem"] is True
    assert {m["ContainerPath"] for m in c["MountPoints"]} == {"/tmp"}
    assert [s["Name"] for s in c["Secrets"]] == ["API_KEY"]
    assert "ssm" in str(c["Secrets"][0]["ValueFrom"])
    assert all(e["Name"] != "API_KEY" for e in c.get("Environment", []))
    assert c["LogConfiguration"]["LogDriver"] == "awslogs" and "HealthCheck" in c
    assert task["Cpu"] == "256" and task["Memory"] == "1024"


def test_service_rolls_back_a_failed_deployment():
    cfg = RES["Service"]["Properties"]["DeploymentConfiguration"]
    assert cfg["DeploymentCircuitBreaker"] == {"Enable": True, "Rollback": True}


def test_registry_scans_and_keeps_tags_immutable():
    repo = RES["Repository"]["Properties"]
    assert repo["ImageScanningConfiguration"]["ScanOnPush"] is True
    assert repo["ImageTagMutability"] == "IMMUTABLE"
    assert RES["LogGroup"]["Properties"]["RetentionInDays"] <= 30


def _subjects():
    trust = RES["DeployRole"]["Properties"]["AssumeRolePolicyDocument"]["Statement"][0]["Condition"]
    assert trust["StringEquals"]["token.actions.githubusercontent.com:aud"] == "sts.amazonaws.com"
    out = []
    for s in trust["StringLike"]["token.actions.githubusercontent.com:sub"]:
        out.append(s["Sub"] if isinstance(s["Sub"], str) else s["Sub"][0])
    return out


def test_deploy_role_trusts_only_this_repo_main_or_production():
    assert _subjects() == [
        "repo:${Owner}@${GitHubOwnerId}/${Name}@${GitHubRepoId}:ref:refs/heads/main",
        "repo:${Owner}@${GitHubOwnerId}/${Name}@${GitHubRepoId}:environment:production",
        "repo:${GitHubRepo}:ref:refs/heads/main",
        "repo:${GitHubRepo}:environment:production",
    ]
    assert "*" not in "".join(_subjects())


def render_subject(template, params):
    """Fill a trust subject the way CloudFormation would, for the default parameters."""
    owner, name = params["GitHubRepo"].split("/")
    values = {**params, "Owner": owner, "Name": name}
    for key, value in values.items():
        template = template.replace("${" + key + "}", str(value))
    return template


def test_trust_matches_the_subject_github_actually_sent():
    # copied from the CloudTrail record of the first, refused deployment (29 Nov 2026)
    sent = "repo:sami-shah-210504@146562101/GridPulse@1448201931:environment:production"
    params = {k: v["Default"] for k, v in STACK["Parameters"].items()}
    assert sent in [render_subject(s, params) for s in _subjects()]


def test_deploy_role_is_least_privilege():
    statements = RES["DeployRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
    actions = [a for s in statements for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])]
    assert not any(a.endswith(":*") or a == "*" for a in actions)
    assert not any(a.startswith(("iam:Create", "iam:Put", "iam:Attach", "ecs:Delete", "ecr:Delete")) for a in actions)
    by_sid = {s["Sid"]: s for s in statements}
    assert by_sid["PassOnlyTheExecutionRole"]["Resource"] == {"GetAtt": "TaskExecutionRole.Arn"}
    assert "service/${Cluster}/gridpulse-api" in by_sid["UpdateOnlyThisService"]["Resource"]["Sub"]
    # wildcard resources only where AWS offers no resource-level permissions
    wildcard = {s["Sid"] for s in statements if s["Resource"] == "*"}
    assert wildcard == {"EcrLogin", "TaskDefinitions", "FindTheRunningTask"}


def test_template_holds_no_secrets():
    text = (ROOT / "aws" / "gridpulse-stack.yaml").read_text().lower()
    for word in ("aws_secret_access_key", "aws_access_key_id", "password", "akia"):
        assert word not in text


def test_deploy_workflow_uses_oidc_not_stored_keys():
    assert DEPLOY["permissions"]["id-token"] == "write"
    assert "AWS_ACCESS_KEY_ID" not in DEPLOY_TEXT and "AWS_SECRET_ACCESS_KEY" not in DEPLOY_TEXT
    assert "role-to-assume: ${{ vars.AWS_DEPLOY_ROLE_ARN }}" in DEPLOY_TEXT


def test_deploy_runs_only_after_ci_succeeds_on_main_and_waits_for_approval():
    on = DEPLOY[True] if True in DEPLOY else DEPLOY["on"]  # PyYAML reads the key `on` as True
    assert on["workflow_run"] == {"workflows": ["CI"], "types": ["completed"], "branches": ["main"]}
    job = DEPLOY["jobs"]["deploy"]
    assert "conclusion == 'success'" in job["if"] and "vars.AWS_DEPLOY_ROLE_ARN != ''" in job["if"]
    assert job["environment"] == "production"
    assert set(on["workflow_dispatch"]["inputs"]["action"]["options"]) == {"deploy", "stop"}


def test_deploy_smoke_tests_with_the_key_and_masks_it():
    assert "::add-mask::$API_KEY" in DEPLOY_TEXT
    assert 'API_KEY="$API_KEY" docker/smoke_test.sh' in DEPLOY_TEXT


@pytest.mark.parametrize("name", ["ECR_REPOSITORY", "ECS_CLUSTER", "ECS_SERVICE", "TASK_FAMILY"])
def test_workflow_names_match_the_stack(name):
    expected = {"ECR_REPOSITORY": RES["Repository"]["Properties"]["RepositoryName"],
                "ECS_CLUSTER": RES["Cluster"]["Properties"]["ClusterName"],
                "ECS_SERVICE": RES["Service"]["Properties"]["ServiceName"],
                "TASK_FAMILY": RES["TaskDefinition"]["Properties"]["Family"]}
    assert DEPLOY["env"][name] == expected[name]
    assert DEPLOY["env"]["API_KEY_PARAMETER"] == STACK["Parameters"]["ApiKeyParameterName"]["Default"]


def test_failed_deployment_prints_the_reason():
    steps = {st.get("name", ""): st for st in DEPLOY["jobs"]["deploy"]["steps"]}
    diag = steps["Why did the deployment fail? (service events and stopped tasks)"]
    assert diag["if"].startswith("failure()")
    assert "stoppedReason" in diag["run"] and "events" in diag["run"]


def test_failed_deployment_scales_the_service_to_zero():
    steps = DEPLOY["jobs"]["deploy"]["steps"]
    names = [st.get("name", "") for st in steps]
    stop = steps[names.index("Stop the service after a failed deployment")]
    assert stop["if"].startswith("failure()") and "--desired-count 0" in stop["run"]
    # after the diagnostics, so the stopped tasks are still listed when they are read
    assert names.index("Why did the deployment fail? (service events and stopped tasks)") < names.index(
        "Stop the service after a failed deployment")


def test_deploy_can_build_the_registry_production_model():
    steps = {st.get("name", ""): st for st in DEPLOY["jobs"]["deploy"]["steps"]}
    inputs = DEPLOY[True]["workflow_dispatch"]["inputs"]   # YAML reads "on" as True
    assert inputs["model_alias"]["options"] == ["dvc", "production"]
    assert inputs["model_alias"]["default"] == "dvc"          # automatic deploys keep the DVC model
    fetch = steps["Fetch the production model from the registry"]
    assert "inputs.model_alias == 'production'" in fetch["if"] and "github.event_name == 'workflow_dispatch'" in fetch["if"]
    assert "--alias production --metrics reports/train_metrics.json" in fetch["run"]
    assert fetch["env"]["MLFLOW_TRACKING_PASSWORD"] == "${{ secrets.DAGSHUB_TOKEN }}"
    # the image tag names the model too, and the DVC model is not pulled over it
    assert "-v$MODEL_VERSION" in steps["Choose the image tag"]["run"]
    assert "steps.registry.outputs.version == ''" in steps["Pull the approved model (not the datasets)"]["if"]
    assert '--build-arg MODEL_VERSION="$MODEL_VERSION"' in steps["Build and push the image"]["run"]
    assert DEPLOY["env"]["MLFLOW_TRACKING_URI"].endswith("/GridPulse.mlflow")
