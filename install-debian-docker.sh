#!/usr/bin/env bash
set -euo pipefail

# BedCheckCV installer for Debian/Linux hosts & containers with Docker installed.
#
# Pulls the prebuilt multi-arch image from GHCR by default (fast, no build needed),
# or builds from source when run inside a cloned repo or with BUILD_FROM_SOURCE=1.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/weegeeday/BedCheckCV/main/install-debian-docker.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/weegeeday/BedCheckCV/main/install-debian-docker.sh | PORT=8080 bash

REPO_URL="${REPO_URL:-https://github.com/weegeeday/BedCheckCV.git}"
BRANCH="${BRANCH:-main}"
INSTALL_DIR="${INSTALL_DIR:-/opt/BedCheckCV}"
IMAGE_NAME="${IMAGE_NAME:-ghcr.io/weegeeday/bedcheckcv:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-bedcheck-cv}"
PORT="${PORT:-8000}"
BUILD_FROM_SOURCE="${BUILD_FROM_SOURCE:-0}"

log() {
  printf '[BedCheckCV] %s\n' "$*"
}

fail() {
  printf '[BedCheckCV] ERROR: %s\n' "$*" >&2
  exit 1
}

# Use sudo only if not root and sudo exists
SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  if command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  else
    fail "Not running as root and 'sudo' is not installed. Re-run as root."
  fi
fi

# 1. Verify Docker is installed and daemon is reachable
if ! command -v docker >/dev/null 2>&1; then
  fail "Docker is not installed. Please install Docker first, then re-run this script."
fi

DOCKER_CMD="docker"
if ! docker info >/dev/null 2>&1; then
  if [ -n "$SUDO" ] && $SUDO docker info >/dev/null 2>&1; then
    DOCKER_CMD="$SUDO docker"
  else
    fail "Docker daemon is not reachable. Ensure the Docker service is running and you have permission to access it."
  fi
fi
log "Docker is available ($($DOCKER_CMD --version))."

# 2. Ensure curl is present for health verification
if ! command -v curl >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    log "Installing curl..."
    export DEBIAN_FRONTEND=noninteractive
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq --no-install-recommends ca-certificates curl
  else
    fail "Missing 'curl' and apt-get is unavailable."
  fi
fi

# 3. Pull published GHCR image, or build from source when requested / inside local repo
if [ "${BUILD_FROM_SOURCE}" = "1" ] || { [ -f "./Dockerfile" ] && [ -f "./app/main.py" ]; }; then
  if [ -f "./Dockerfile" ] && [ -f "./app/main.py" ]; then
    BUILD_DIR="$(pwd)"
    log "Building from local BedCheckCV directory: ${BUILD_DIR}"
  else
    if ! command -v git >/dev/null 2>&1; then
      export DEBIAN_FRONTEND=noninteractive
      $SUDO apt-get update -qq
      $SUDO apt-get install -y -qq --no-install-recommends ca-certificates git
    fi
    if [ -d "${INSTALL_DIR}/.git" ]; then
      log "Updating existing repo in ${INSTALL_DIR}..."
      $SUDO git -C "${INSTALL_DIR}" fetch origin "${BRANCH}"
      $SUDO git -C "${INSTALL_DIR}" checkout "${BRANCH}"
      $SUDO git -C "${INSTALL_DIR}" pull --ff-only origin "${BRANCH}"
    else
      log "Cloning ${REPO_URL} (branch: ${BRANCH}) into ${INSTALL_DIR}..."
      $SUDO mkdir -p "$(dirname "${INSTALL_DIR}")"
      $SUDO git clone --depth 1 --branch "${BRANCH}" "${REPO_URL}" "${INSTALL_DIR}"
    fi
    BUILD_DIR="${INSTALL_DIR}"
  fi
  log "Building Docker image ${IMAGE_NAME}..."
  $DOCKER_CMD build -t "${IMAGE_NAME}" "${BUILD_DIR}"
else
  log "Pulling published image ${IMAGE_NAME}..."
  if ! $DOCKER_CMD pull "${IMAGE_NAME}"; then
    log "Pull failed; falling back to source build..."
    if ! command -v git >/dev/null 2>&1; then
      export DEBIAN_FRONTEND=noninteractive
      $SUDO apt-get update -qq
      $SUDO apt-get install -y -qq --no-install-recommends ca-certificates git
    fi
    if [ -d "${INSTALL_DIR}/.git" ]; then
      $SUDO git -C "${INSTALL_DIR}" fetch origin "${BRANCH}"
      $SUDO git -C "${INSTALL_DIR}" checkout "${BRANCH}"
      $SUDO git -C "${INSTALL_DIR}" pull --ff-only origin "${BRANCH}"
    else
      $SUDO mkdir -p "$(dirname "${INSTALL_DIR}")"
      $SUDO git clone --depth 1 --branch "${BRANCH}" "${REPO_URL}" "${INSTALL_DIR}"
    fi
    $DOCKER_CMD build -t "${IMAGE_NAME}" "${INSTALL_DIR}"
  fi
fi

# 4. Replace any existing container and start BedCheckCV
if $DOCKER_CMD ps -a --format '{{.Names}}' | grep -Fxq "${CONTAINER_NAME}"; then
  log "Removing existing container ${CONTAINER_NAME}..."
  $DOCKER_CMD rm -f "${CONTAINER_NAME}" >/dev/null
fi

log "Starting container ${CONTAINER_NAME} on port ${PORT}..."
$DOCKER_CMD run -d \
  --name "${CONTAINER_NAME}" \
  --restart unless-stopped \
  -p "${PORT}:8000" \
  "${IMAGE_NAME}" >/dev/null

# 5. Wait for health check
log "Waiting for http://127.0.0.1:${PORT}/health ..."
HEALTH_OK=0
for _ in $(seq 1 30); do
  if RESPONSE="$(curl -fsS "http://127.0.0.1:${PORT}/health" 2>/dev/null)"; then
    HEALTH_OK=1
    log "Service is healthy: ${RESPONSE}"
    break
  fi
  sleep 1
done

if [ "${HEALTH_OK}" -ne 1 ]; then
  log "Container logs:"
  $DOCKER_CMD logs --tail 50 "${CONTAINER_NAME}" >&2 || true
  fail "BedCheckCV did not become healthy within 30 seconds."
fi

log "Installation complete!"
log "API docs:   http://<host-ip>:${PORT}/docs"
log "Health URL: http://<host-ip>:${PORT}/health"
log "Check URL:  POST http://<host-ip>:${PORT}/check"
