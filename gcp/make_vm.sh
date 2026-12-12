#!/bin/bash
# Try to create the training VM across zones. Usage: make_vm.sh spot|ondemand
MODE=${1:-spot}
EXTRA=""
[ "$MODE" = spot ] && EXTRA="--provisioning-model=SPOT --instance-termination-action=STOP"

SPECS=(
  "us-east4-c g2-standard-8 nvidia-l4" "us-east4-a g2-standard-8 nvidia-l4"
  "us-central1-a g2-standard-8 nvidia-l4" "us-central1-b g2-standard-8 nvidia-l4" "us-central1-c g2-standard-8 nvidia-l4"
  "us-east1-c g2-standard-8 nvidia-l4" "us-east1-d g2-standard-8 nvidia-l4"
  "us-west1-a g2-standard-8 nvidia-l4" "us-west1-b g2-standard-8 nvidia-l4" "us-west4-a g2-standard-8 nvidia-l4"
  "us-east4-c n1-standard-8 nvidia-tesla-t4" "us-central1-a n1-standard-8 nvidia-tesla-t4" "us-central1-b n1-standard-8 nvidia-tesla-t4"
  "us-east1-c n1-standard-8 nvidia-tesla-t4" "us-west1-a n1-standard-8 nvidia-tesla-t4" "us-west1-b n1-standard-8 nvidia-tesla-t4"
)

for spec in "${SPECS[@]}"; do
  read -r zone machine gpu <<< "$spec"
  region=${zone%-*}
  if ! gcloud compute routers describe nat-router --region="$region" >/dev/null 2>&1; then
    gcloud compute routers create nat-router --network=default --region="$region" >/dev/null 2>&1
    gcloud compute routers nats create nat-config --router=nat-router --region="$region" \
      --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges >/dev/null 2>&1
  fi
  echo "== $MODE $zone $machine $gpu"
  out=$(gcloud compute instances create smolvla-train --zone="$zone" --machine-type="$machine" \
    --accelerator=type="$gpu",count=1 --maintenance-policy=TERMINATE --no-address \
    --image-family=common-cu129-ubuntu-2404-nvidia-580 --image-project=deeplearning-platform-release \
    --boot-disk-size=150GB --boot-disk-type=pd-balanced --metadata=install-nvidia-driver=True \
    --labels=purpose=smolvla $EXTRA 2>&1)
  if gcloud compute instances describe smolvla-train --zone="$zone" --format="value(status)" >/dev/null 2>&1; then
    echo "CREATED $zone $machine $gpu"
    exit 0
  fi
  echo "$out" | grep -oE "ZONE_RESOURCE_POOL_EXHAUSTED|STOCKOUT|QUOTA[A-Z_]*|ERROR.*" | head -1
done
exit 1
