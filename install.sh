#!/bin/sh
set -eu

RELEASE_URL="${AUDIOQA_RELEASE_URL:-https://github.com/hippomasters/audio-qa-app/releases/latest/download}"
TORCH_BACKEND="${AUDIOQA_TORCH_BACKEND:-auto}"
UV_VERSION=0.14.0
MIN_GPU_MIB=7600
MIN_DRIVER=580
LIBRARY="${AUDIOQA_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/audio-qa}"
if [ -f "$LIBRARY/app.sqlite" ]; then FIRST=no; MIN_DISK_GB=10; else FIRST=yes; MIN_DISK_GB=30; fi
MIN_DISK_GB="${AUDIOQA_MIN_DISK_GB:-$MIN_DISK_GB}"

say() { printf '%s\n' "$*"; }
fail() { printf '\n%s\n' "$*" >&2; exit 1; }

check_computer() {
  case "$(uname -s)" in
    Linux) ;;
    Darwin) fail "Audio Q&A does not run on a Mac yet. It needs an NVIDIA graphics card with 8 GB of memory. Nothing was installed." ;;
    *) fail "This installer is for Linux. Nothing was installed." ;;
  esac
  [ "$(uname -m)" = x86_64 ] || fail "Audio Q&A needs a computer with an x86-64 processor. Nothing was installed."
  command -v curl >/dev/null || fail "The installer needs the program curl. Install it and run this command again."
  command -v nvidia-smi >/dev/null ||
    fail "Audio Q&A needs an NVIDIA graphics card with 8 GB of memory and the NVIDIA driver. None was found. Nothing was installed."
  memory=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -n 1 | tr -d ' ')
  case "$memory" in
    '' | *[!0-9]*) fail "The NVIDIA driver does not work. Install or repair it, then run this command again. Nothing was installed." ;;
  esac
  [ "$memory" -ge "$MIN_GPU_MIB" ] ||
    fail "Audio Q&A needs a graphics card with 8 GB of memory. This one has $((memory / 1024)) GB. Nothing was installed."
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' ')
  case "${driver%%.*}" in
    '' | *[!0-9]*) fail "The version of the NVIDIA driver could not be read. Repair the driver, then run this command again. Nothing was installed." ;;
  esac
  [ "${driver%%.*}" -ge "$MIN_DRIVER" ] ||
    fail "Audio Q&A needs version $MIN_DRIVER or newer of the NVIDIA driver. This computer has version $driver. Update the driver, restart the computer and run this command again. Nothing was installed."
  free=$(df -Pk "$HOME" | awk 'NR == 2 { print int($4 / 1000000) }')
  [ "$free" -ge "$MIN_DISK_GB" ] ||
    fail "Audio Q&A needs $MIN_DISK_GB GB of free disk space. There are $free GB. Nothing was installed."
}

find_uv() {
  PATH="$HOME/.local/bin:$PATH"
  if command -v uv >/dev/null && uv tool install --help 2>/dev/null | grep -q -- --torch-backend; then
    return
  fi
  say "Installing uv, the tool that installs Python programs..."
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$HOME/.local/bin" sh >/dev/null 2>&1 ||
    fail "uv could not be installed. Check the internet connection and run this command again."
  hash -r
}

download() {
  curl -LsSf --retry 3 -o "$tmp/$1" "$RELEASE_URL/$1" || fail "The download of $1 failed. Check the internet connection and run this command again."
}

main() {
  check_computer
  find_uv
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT

  say "Downloading Audio Q&A..."
  download SHA256SUMS
  wheel=$(awk '$2 ~ /\.whl$/ { print $2 }' "$tmp/SHA256SUMS")
  download "$wheel"
  download constraints.txt
  (cd "$tmp" && grep -E '(\.whl|constraints\.txt)$' SHA256SUMS | sha256sum -c --quiet -) ||
    fail "The downloaded files are damaged. Run this command again."

  program="$(uv tool dir --bin)/audio-qa"
  if [ -x "$program" ]; then "$program" stop >/dev/null || true; fi

  say "Installing. This downloads about 3 GB and can take several minutes..."
  uv tool install --force --managed-python --python 3.12 --torch-backend "$TORCH_BACKEND" --constraints "$tmp/constraints.txt" "$tmp/$wheel" ||
    fail "The installation failed. The messages above show the reason."

  "$program" shortcut >/dev/null
  if [ "$FIRST" = yes ]; then "$program" autostart on >/dev/null || say "Audio Q&A will not start with the computer. You can change this in its settings."; fi
  say "Audio Q&A is installed. You can open it from the applications menu."
  "$program" open
}

main
