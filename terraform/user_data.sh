#!/bin/bash
# Bootstrap an Ubuntu EC2 to run the PPE detection container.
set -eux

# basics
apt-get update -y
apt-get install -y ca-certificates curl gnupg lsb-release

# docker
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg
chmod a+r /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable" | tee /etc/apt/sources.list.d/docker.list > /dev/null
apt-get update -y
apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
usermod -aG docker ubuntu

# nvidia container toolkit (only useful if instance has a GPU)
if command -v lspci >/dev/null && lspci | grep -qi nvidia; then
  distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
  curl -s -L https://nvidia.github.io/libnvidia-container/gpgkey | apt-key add -
  curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update -y
  apt-get install -y nvidia-container-toolkit
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
fi

# pull + run the container
# image is pushed by the deploy step in CI; tag is :prod
docker pull "${PPE_IMAGE:-ghcr.io/sudsho/ppe-detection:prod}" || true

cat >/etc/systemd/system/ppe.service <<'UNIT'
[Unit]
Description=PPE detection (streamlit + fastapi via docker-compose)
Requires=docker.service
After=docker.service

[Service]
Restart=always
WorkingDirectory=/opt/ppe
ExecStart=/usr/bin/docker compose -f docker-compose.yml up
ExecStop=/usr/bin/docker compose -f docker-compose.yml down

[Install]
WantedBy=multi-user.target
UNIT

mkdir -p /opt/ppe
# docker-compose.yml is dropped by an out-of-band scp / s3 sync in real deploys.

systemctl daemon-reload
systemctl enable ppe.service
# don't start ppe.service yet -- compose file isn't present at first boot.
