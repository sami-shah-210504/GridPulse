# Running GridPulse on Kubernetes (kind)

The prediction API runs as a Kubernetes **Deployment** (2 replicas) behind a **Service**, on a
local cluster made with [kind](https://kind.sigs.k8s.io/) (Kubernetes inside Docker). The spec
allows a local cluster; the cloud deployment is ECS (docs/aws_deployment.md).

| File | What it defines |
| --- | --- |
| `k8s/kind-config.yaml` | One-node cluster `gridpulse`; NodePort 30080 mapped to `http://localhost:8080` (localhost only) |
| `k8s/api-deployment.yaml` | 2 replicas of `gridpulse-api:local`; readiness probe `GET /health` (model loaded), liveness probe TCP 8000; CPU and memory requests and limits; non-root, read-only root filesystem, no privilege escalation, all capabilities dropped; writable `/tmp` from an `emptyDir`; API key from a Secret; rolling updates that never go below 2 ready pods |
| `k8s/api-service.yaml` | NodePort Service spreading requests over the ready pods |

## 1. Install the tools (once)

Docker is already installed. Add `kubectl` and `kind` (about 60 MB together):

```bash
mkdir -p ~/.local/bin
curl -Lo ~/.local/bin/kubectl "https://dl.k8s.io/release/$(curl -Ls https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
curl -Lo ~/.local/bin/kind https://kind.sigs.k8s.io/dl/latest/kind-linux-amd64
chmod +x ~/.local/bin/kubectl ~/.local/bin/kind
export PATH="$HOME/.local/bin:$PATH"     # add this line to ~/.bashrc as well
kubectl version --client && kind version
```

## 2. Create the cluster and load the image

```bash
kind create cluster --config k8s/kind-config.yaml        # first time downloads the node image (~400 MB)
kubectl get nodes                                        # gridpulse-control-plane   Ready

docker image ls gridpulse-api:local                      # built in Step 9 (docker compose build)
kind load docker-image gridpulse-api:local --name gridpulse
```

## 3. Secret and deployment

```bash
kubectl create secret generic gridpulse-api-key \
  --from-literal=API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
kubectl apply -f k8s/api-deployment.yaml -f k8s/api-service.yaml
kubectl rollout status deployment/gridpulse-api          # waits until both pods are ready
kubectl get pods -o wide
kubectl get deployment,service gridpulse-api
```

The key exists only inside the cluster. To use it from the terminal:

```bash
KEY=$(kubectl get secret gridpulse-api-key -o jsonpath='{.data.API_KEY}' | base64 -d)
curl -s localhost:8080/health; echo
curl -s -H "X-API-Key: $KEY" -H "Content-Type: application/json" -d @docker/sample_request.json localhost:8080/predict; echo
API_KEY="$KEY" docker/smoke_test.sh http://localhost:8080
```

## 4. Demonstrations required by the spec (3.10)

**Load balancing across replicas.** Each response names the pod that served it (`instance` in
`/health`, header `X-Served-By`):

```bash
for i in $(seq 1 20); do curl -s localhost:8080/health | python3 -c 'import json,sys; print(json.load(sys.stdin)["instance"])'; done | sort | uniq -c
```

**Scaling.**

```bash
kubectl scale deployment/gridpulse-api --replicas=3
kubectl rollout status deployment/gridpulse-api
kubectl get pods
# run the load-balancing loop again: three pod names
kubectl scale deployment/gridpulse-api --replicas=2
```

**A failed container is restarted.** Stop the server process inside one pod; the container
exits and the kubelet restarts it (RESTARTS goes from 0 to 1). The other replica keeps serving
in the meantime:

```bash
POD=$(kubectl get pods -l app=gridpulse-api -o jsonpath='{.items[0].metadata.name}')
kubectl exec "$POD" -- sh -c 'kill -INT 1'     # PID 1 is Gunicorn; SIGINT makes it stop at once
kubectl get pods -w          # watch: the pod goes Error/Completed, then Running again with RESTARTS 1; Ctrl+C to stop
kubectl describe pod "$POD" | sed -n '/Last State/,/Exit Code/p'
```

**A deleted pod is replaced.** The ReplicaSet creates a new pod with a new name:

```bash
kubectl delete pod "$POD"
kubectl get pods             # a new pod name appears; the count returns to 2
```

**Readiness gates traffic.** A pod only receives requests once `/health` says the model is
loaded; `kubectl describe pod` shows the probe settings and any failed checks under Events.

## 5. Clean up

```bash
kind delete cluster --name gridpulse
```

## Limitations

- One node, so "high availability" here means surviving a crashed container or pod, not a
  failed machine.
- The NodePort Service balances per connection inside one node; there is no external load
  balancer or ingress controller.
- No HorizontalPodAutoscaler: kind has no metrics server by default, so scaling is manual.
- The image is loaded into the cluster by hand; a real cluster would pull it from ECR.
