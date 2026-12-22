#!/usr/bin/env bash
# AmpereXceed (`vx`) Linux Installer
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/AmpereXceed/main/scripts/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/AmpereXceed/main/scripts/install.sh | bash -s -- --host
# Optional env vars:
#   VX_VERSION=v0.7.2                Install a specific release tag (default: latest)
#   VX_VARIANT=cuda|host             Select CUDA (default) or host-only archive
#   VX_INSTALL_DIR=/usr/local/bin    Destination directory (default: $HOME/.local/bin)
#   VX_REPO=wjsghk7664/AmpereXceed   Override GitHub repository
#   VX_ASSET=<asset-name>            Override release asset filename
set -euo pipefail

REPO="${VX_REPO:-wjsghk7664/AmpereXceed}"
VERSION="${VX_VERSION:-latest}"
VARIANT="${VX_VARIANT:-cuda}"
INSTALL_DIR="${VX_INSTALL_DIR:-$HOME/.local/bin}"
ASSET_OVERRIDE="${VX_ASSET:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host|--host-only)
      VARIANT="host"
      shift
      ;;
    --cuda)
      VARIANT="cuda"
      shift
      ;;
    --version)
      VERSION="${2:?--version requires a release tag}"
      shift 2
      ;;
    --install-dir)
      INSTALL_DIR="${2:?--install-dir requires a path}"
      shift 2
      ;;
    --asset)
      ASSET_OVERRIDE="${2:?--asset requires a filename}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: install.sh [--cuda|--host] [--version TAG] [--install-dir DIR] [--asset FILE]"
      exit 0
      ;;
    *)
      echo "Error: unknown argument '$1'" >&2
      exit 1
      ;;
  esac
done

OS="$(uname -s)"
if [[ "$OS" != "Linux" ]]; then
  echo "Error: install.sh supports Linux only (detected: $OS). On Windows, use scripts/install.ps1." >&2
  exit 1
fi

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64)
    ARCH_NORM="x86_64"
    ;;
  aarch64|arm64)
    ARCH_NORM="aarch64"
    ;;
  *)
    echo "Error: unsupported CPU architecture '$ARCH' (expected x86_64 or aarch64)." >&2
    exit 1
    ;;
esac

TAG="$VERSION"
if [[ "$VERSION" == "latest" ]]; then
  EFFECTIVE_URL="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest" || true)"
  if [[ "$EFFECTIVE_URL" == */releases/tag/* ]]; then
    TAG="${EFFECTIVE_URL##*/}"
    BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
  else
    BASE_URL="https://github.com/${REPO}/releases/latest/download"
  fi
else
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[vx] Fetching SHA256SUMS.txt (${TAG}) from ${REPO}..."
curl -fL --retry 3 --retry-delay 2 "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

lookup_sha() {
  local target="$1"
  awk -v f="$target" '{ name=$2; sub(/^\*/, "", name); if (name == f) { print tolower($1); exit } }' "${TMP_DIR}/SHA256SUMS.txt"
}

find_matching_asset() {
  local re="$1"
  awk -v re="$re" '{ name=$2; sub(/^\*/, "", name); if (name ~ re) { print name; exit } }' "${TMP_DIR}/SHA256SUMS.txt"
}

if [[ -n "$ASSET_OVERRIDE" ]]; then
  ASSET="$ASSET_OVERRIDE"
elif [[ "$VARIANT" == "host" ]]; then
  EXACT_HOST="amperexceed-${TAG}-linux-${ARCH_NORM}-host.tar.gz"
  if [[ "$TAG" != "latest" && -n "$(lookup_sha "$EXACT_HOST")" ]]; then
    ASSET="$EXACT_HOST"
  else
    ASSET="$(find_matching_asset "^amperexceed-.*-linux-${ARCH_NORM}-host\\.tar\\.gz$")"
  fi
else
  EXACT_CUDA="amperexceed-${TAG}-linux-${ARCH_NORM}-ampere-sm80-sm86-cuda12.9.tar.gz"
  if [[ "$TAG" != "latest" && -n "$(lookup_sha "$EXACT_CUDA")" ]]; then
    ASSET="$EXACT_CUDA"
  else
    ASSET="$(find_matching_asset "^amperexceed-.*-linux-${ARCH_NORM}-ampere-.*\\.tar\\.gz$")"
  fi
  if [[ -z "$ASSET" ]]; then
    STANDALONE_BIN="vx-linux-${ARCH_NORM}-cuda"
    if [[ -n "$(lookup_sha "$STANDALONE_BIN")" ]]; then
      ASSET="$STANDALONE_BIN"
    fi
  fi
fi

if [[ -z "${ASSET:-}" ]]; then
  echo "Error: no matching Linux (${ARCH_NORM}, variant=${VARIANT}) asset found in SHA256SUMS.txt for ${REPO} (${TAG})." >&2
  echo "Tip: pass --host (or VX_VARIANT=host) for host-only builds, or VX_ASSET=<filename> to override." >&2
  exit 1
fi

EXPECTED_SHA="$(lookup_sha "$ASSET")"
if [[ -z "$EXPECTED_SHA" ]]; then
  echo "Error: could not find ${ASSET} entry in SHA256SUMS.txt" >&2
  exit 1
fi

echo "[vx] Downloading ${ASSET} (${TAG}) from ${REPO}..."
curl -fL --retry 3 --retry-delay 2 "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA="$(sha256sum "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA="$(shasum -a 256 "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
else
  echo "Error: neither sha256sum nor shasum is installed; cannot verify checksum." >&2
  exit 1
fi

if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "Error: SHA-256 mismatch for ${ASSET}!" >&2
  echo "  expected: ${EXPECTED_SHA}" >&2
  echo "  actual  : ${ACTUAL_SHA}" >&2
  exit 1
fi
echo "[vx] SHA-256 verified (${ACTUAL_SHA:0:16}...)"

mkdir -p "$INSTALL_DIR"
if [[ "$ASSET" == *.tar.gz ]]; then
  mkdir -p "${TMP_DIR}/extract"
  tar -xzf "${TMP_DIR}/${ASSET}" -C "${TMP_DIR}/extract"
  VX_BIN="$(find "${TMP_DIR}/extract" -type f -name vx | head -n 1)"
  if [[ -z "$VX_BIN" ]]; then
    echo "Error: archive ${ASSET} does not contain vx binary" >&2
    exit 1
  fi
  BIN_DIR="$(dirname "$VX_BIN")"
  for b in vx vx-serve vx-spec vx-prefill vx-tier; do
    if [[ -f "${BIN_DIR}/${b}" ]]; then
      install -m 0755 "${BIN_DIR}/${b}" "${INSTALL_DIR}/${b}"
    fi
  done
else
  install -m 0755 "${TMP_DIR}/${ASSET}" "${INSTALL_DIR}/vx"
fi

echo "[vx] Installed to ${INSTALL_DIR}/vx"
"${INSTALL_DIR}/vx" --version || true

case ":$PATH:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

echo ""
echo "Quick Start:"
echo "  vx probe"
echo "  vx pull --list"
echo "  vx list"
echo "  vx serve <model.gguf|model.fitq|dir>"
