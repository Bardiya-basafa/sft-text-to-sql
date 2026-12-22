#!/usr/bin/env bash
# One-time setup for USE_DRIVE on Kaggle. Run it on a computer with a browser.
# Logs in to Google Drive and prints one line to save as the Kaggle secret GDRIVE_RCLONE_CONF.
# Needs rclone and your own Google OAuth client ID; the README explains how to create one.
# Usage: bash scripts/setup_kaggle_drive.sh
set -euo pipefail

if ! command -v rclone >/dev/null 2>&1; then
  echo "rclone is not installed. Get it from https://rclone.org/downloads/ and run this again." >&2
  exit 1
fi

read -rp "Google OAuth client ID: " client_id
read -rsp "Google OAuth client secret (hidden): " client_secret
echo
if [ -z "$client_id" ] || [ -z "$client_secret" ]; then
  echo "Both values are required." >&2
  exit 1
fi

umask 077
workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT
conf="$workdir/rclone.conf"
printf '[gdrive]\ntype = drive\nscope = drive\nclient_id = %s\nclient_secret = %s\n' \
  "$client_id" "$client_secret" > "$conf"

echo
echo "Answer y to use the web browser, then n to the Shared Drive question."
rclone --config "$conf" config reconnect gdrive:

echo "Checking access to Drive..."
rclone --config "$conf" mkdir gdrive:sft-text-to-sql/artifacts

echo
echo "Success. Save the line below as the Kaggle secret GDRIVE_RCLONE_CONF."
echo "It gives full access to your Google Drive, so treat it like a password."
echo
base64 < "$conf" | tr -d '\n'
echo
