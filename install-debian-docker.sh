#!/usr/bin/env bash
set -euo pipefail

# BedCheckCV installer for Debian containers/hosts with Docker already installed.
#
# Usage:
#   ./install-debian-docker.sh
#   PORT=8080 ./install-debian-docker.sh
#   curl -fsSL https://raw.githubusercontent.com/weegeeday/BedCheckCV/main/install-debian-docker.sh | bash

REPO_URL="${REPO_URL:-https://github.com/weegeeday/BedCheckCV.git}"
BRANCH="${BRANCH:-main}"
INSTALL_DIR="${INSTALL_DIR:-/opt/BedCheckCV}"
IMAGE_NAME="${IMAGE_NAME:-bedcheck-cv:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-bedcheck-cv}"
PORT="${PORT:-8000}"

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

# 2. Ensure minimal Debian tools (git, curl, ca-certificates) are present
MISSING_PKGS=()
command -v git >/dev/null 2>&1 || MISSING_PKGS+=(git)
command -v curl >/dev/null 2>&1 || MISSING_PKGS+=(curl)

if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
  if command -v apt-get >/dev/null 2>&1; then
    log "Installing missing packages: ${MISSING_PKGS[*]} ca-certificates"
    export DEBIAN_FRONTEND=noninteractive
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq --no-install-recommends ca-certificates "${MISSING_PKGS[@]}"
  else
    fail "Missing required tools (${MISSING_PKGS[*]}) and apt-get is unavailable."
  fi
fi

# 3. Locate or clone the repository
if [ -f "./Dockerfile" ] && [ -f "./app/main.py" ]; then
  BUILD_DIR="$(pwd)"
  log "Using local BedCheckCV directory: ${BUILD_DIR}"
else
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

# 4. Build Docker image
log "Building Docker image ${IMAGE_NAME}..."
$DOCKER_CMD build -t "${IMAGE_NAME}" "${BUILD_DIR}"

# 5. Replace any existing container and start BedCheckCV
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

# 6. Wait for health check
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
log "API docs:   http://<container-ip>:${PORT}/docs"
log "Health URL: http://<container-ip>:${PORT}/health"
log "Check URL:  POST http://<container-ip>:${PORT}/check"
