#!/bin/bash
# Colab: publish the dashboard (:5173) with a Cloudflare quick tunnel; URL -> /content/logs/url.txt and Drive runs/url.txt
pkill -f "cloudflared tunnel"
[ -x /content/cloudflared ] || (curl -sL -o /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /content/cloudflared)
nohup /content/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:5173 > /content/logs/tunnel.log 2>&1 &
for i in $(seq 1 40); do grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" /content/logs/tunnel.log | head -1 > /content/logs/url.txt; [ -s /content/logs/url.txt ] && break; sleep 2; done
cat /content/logs/url.txt
rclone copy /content/logs/url.txt "gdrive:Projects/Crack Robot Test Bench/runs" -q
