# Deploy notes

The model + app run on a single g4dn.xlarge in ap-south-1, fronted by an ALB
with TLS terminated at the ALB.

## Topology

```
client -> ALB :443 (TLS) -> Target Group :80 -> EC2 (g4dn.xlarge) -> nginx
                                                                       /        -> streamlit:8501
                                                                       /api/    -> fastapi:8000
```

- ALB is in two public subnets (one per AZ) for high availability.
- ACM cert is for `ppe.example.com`; CNAME the ALB DNS in route 53.
- The target group health check hits `/api/health`.

## EC2 setup

Done by `terraform/user_data.sh`:
- install docker + docker compose
- install nvidia-container-toolkit if a gpu is present
- pull the prod image
- install `ppe.service` systemd unit (compose up at boot)

## First-time deploy

```bash
# 1. build + push the image
docker build -t ghcr.io/sudsho/ppe-detection:prod .
docker push ghcr.io/sudsho/ppe-detection:prod

# 2. provision the ec2
cd terraform
terraform init
terraform apply -var "key_name=ppe-key" -var "vpc_id=vpc-xxxx" -var "subnet_id=subnet-xxxx"

# 3. drop docker-compose.yml + nginx.conf + weights onto the box
HOST=$(terraform output -raw public_ip)
ssh ubuntu@$HOST 'sudo mkdir -p /opt/ppe && sudo chown ubuntu /opt/ppe'
scp docker-compose.yml deploy/nginx.conf ubuntu@$HOST:/opt/ppe/
scp -r runs/train/ppe-exp/weights/best.pt ubuntu@$HOST:/opt/ppe/weights/

# 4. start
ssh ubuntu@$HOST 'cd /opt/ppe && sudo docker compose up -d'
```

## ALB notes (manual setup, terraform module to follow)

- create target group: type=instance, port=80, healthcheck=`/api/health`
- create listener on :443 with the ACM cert, default action = forward to target group
- redirect listener on :80 -> :443

## Rollback

If a deploy goes sideways:
```bash
ssh ubuntu@$HOST 'cd /opt/ppe && sudo docker compose down'
ssh ubuntu@$HOST 'sudo docker pull ghcr.io/sudsho/ppe-detection:prod-prev && sudo docker tag ghcr.io/sudsho/ppe-detection:prod-prev ghcr.io/sudsho/ppe-detection:prod'
ssh ubuntu@$HOST 'cd /opt/ppe && sudo docker compose up -d'
```

## Cost note

g4dn.xlarge is ~ $0.526/hr on-demand in ap-south-1 (Mar 2022 list price). For
an internal demo with bursty traffic, a t3.large + onnx-runtime is a viable
cheaper path.
