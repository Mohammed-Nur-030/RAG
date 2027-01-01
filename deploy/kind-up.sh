#!/usr/bin/env bash
# Recreate the local cluster + registry from scratch (the cluster is disposable; git is the truth).
# Follows kind's "local registry" guide: https://kind.sigs.k8s.io/docs/user/local-registry/
set -euo pipefail
cd "$(dirname "$0")"
REG_NAME=kind-registry
REG_PORT=5001

# 1. A registry container, published on localhost:5001. Survives cluster rebuilds.
if [ "$(docker inspect -f '{{.State.Running}}' "$REG_NAME" 2>/dev/null || true)" != "true" ]; then
  docker run -d --restart=always -p "127.0.0.1:${REG_PORT}:5000" --network bridge --name "$REG_NAME" registry:2
fi

# 2. The cluster, with containerd's registry config_path enabled (see kind-cluster.yaml).
kind get clusters | grep -qx rag || kind create cluster --config kind-cluster.yaml

# 3. Tell the node: "localhost:5001" means the registry container, reached by name on the kind network.
for node in $(kind get nodes --name rag); do
  docker exec "$node" mkdir -p "/etc/containerd/certs.d/localhost:${REG_PORT}"
  printf '[host."http://%s:5000"]\n' "$REG_NAME" | docker exec -i "$node" cp /dev/stdin "/etc/containerd/certs.d/localhost:${REG_PORT}/hosts.toml"
done

# 4. Put the registry on the cluster's Docker network so the node can resolve "kind-registry".
[ "$(docker inspect -f '{{json .NetworkSettings.Networks.kind}}' "$REG_NAME")" = "null" ] && docker network connect kind "$REG_NAME"

# 5. Document the registry for tools that look for it (KEP-1755).
kubectl apply -f - <<YAML
apiVersion: v1
kind: ConfigMap
metadata:
  name: local-registry-hosting
  namespace: kube-public
data:
  localRegistryHosting.v1: |
    host: "localhost:${REG_PORT}"
YAML
echo "cluster 'rag' + registry localhost:${REG_PORT} ready"
