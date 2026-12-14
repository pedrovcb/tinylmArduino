#!/usr/bin/env bash
# One-command isolated setup: local .venv + pinned arduino-cli + pinned cores.
# Never installs anything globally, never touches the Arduino IDE, never uses sudo.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
VENV="$ROOT/.venv"
TOOLS="$ROOT/.tools/arduino"

say() { printf '\033[36m==>\033[0m %s\n' "$*"; }
fail() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

command -v "$PYTHON" >/dev/null || fail "python3 not found; install Python 3.10+"

"$PYTHON" - <<'EOF' || fail "Python 3.10 or newer is required"
import sys
raise SystemExit(0 if sys.version_info >= (3, 10) else 1)
EOF

if [ ! -d "$VENV" ]; then
  say "creating .venv"
  "$PYTHON" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

say "installing Python dependencies (bench extra, no PyTorch)"
python -m pip install --upgrade pip >/dev/null
if python -m pip install -q --require-hashes -r requirements.lock 2>/dev/null; then
  say "installed from requirements.lock (hashes verified)"
else
  say "lock hashes do not apply to this platform; falling back to requirements.txt"
  python -m pip install -q -r requirements.txt
fi
python -m pip install -q -e . --no-deps

# ---------------------------------------------------------------------------
# arduino-cli, pinned
# ---------------------------------------------------------------------------
mkdir -p "$TOOLS"

read -r CLI_VERSION ASSET SHA < <(python - <<'EOF'
import platform, sys
import yaml

data = yaml.safe_load(open("config/toolchain.lock.yaml"))
system = platform.system().lower()
machine = platform.machine().lower()
if system == "linux":
    key = {"x86_64": "linux_amd64", "aarch64": "linux_arm64", "armv7l": "linux_armv7"}.get(machine)
elif system == "darwin":
    key = {"x86_64": "darwin_amd64", "arm64": "darwin_arm64"}.get(machine)
else:
    key = None
if key is None:
    sys.exit("unsupported platform for the pinned arduino-cli; use setup.ps1 on Windows")
asset = data["arduino_cli"]["assets"][key]
print(data["arduino_cli"]["version"], asset["archive"], asset["sha256"])
EOF
)

CLI_BIN="$TOOLS/arduino-cli"
if [ -x "$CLI_BIN" ] && "$CLI_BIN" version 2>/dev/null | grep -q "$CLI_VERSION"; then
  say "arduino-cli $CLI_VERSION already installed"
else
  say "downloading arduino-cli $CLI_VERSION ($ASSET)"
  URL="https://github.com/arduino/arduino-cli/releases/download/v${CLI_VERSION}/${ASSET}"
  TMP="$(mktemp -d)"
  if command -v curl >/dev/null; then
    curl -fsSL "$URL" -o "$TMP/$ASSET"
  else
    wget -q "$URL" -O "$TMP/$ASSET"
  fi
  echo "$SHA  $TMP/$ASSET" | sha256sum -c - >/dev/null || fail "sha256 mismatch for $ASSET"
  case "$ASSET" in
    *.tar.gz) tar -xzf "$TMP/$ASSET" -C "$TOOLS" arduino-cli ;;
    *.zip) unzip -oq "$TMP/$ASSET" arduino-cli -d "$TOOLS" ;;
  esac
  chmod +x "$CLI_BIN"
  rm -rf "$TMP"
fi

CFG="$TOOLS/arduino-cli.yaml"
if [ ! -f "$CFG" ]; then
  cat > "$CFG" <<EOF
directories:
  data: $TOOLS/data
  downloads: $TOOLS/staging
  user: $TOOLS/user
EOF
fi

say "installing pinned cores into .tools/arduino"
"$CLI_BIN" --config-file "$CFG" core update-index >/dev/null
while read -r CORE VERSION; do
  [ -z "${CORE:-}" ] && continue
  "$CLI_BIN" --config-file "$CFG" core install "${CORE}@${VERSION}" >/dev/null
  say "  ${CORE}@${VERSION}"
done < <(python - <<'EOF'
import yaml
data = yaml.safe_load(open("config/toolchain.lock.yaml"))
for core, version in data["cores"].items():
    if version:
        print(core, version)
EOF
)

cat > "$ROOT/.tools/env.sh" <<EOF
# source this to put the pinned arduino-cli first on PATH
export PATH="$TOOLS:\$PATH"
export ARDUINO_DIRECTORIES_DATA="$TOOLS/data"
export ARDUINO_DIRECTORIES_USER="$TOOLS/user"
EOF

say "done. Next steps:"
echo "  source .venv/bin/activate"
echo "  tinylm doctor"
echo "  tinylm run --board sim --suite smoke"
echo
echo "Serial port permission (Linux) is the only step that may need your user:"
echo "  sudo usermod -aG dialout \$USER   # then log out and back in"
