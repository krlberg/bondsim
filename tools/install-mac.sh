#!/bin/sh
# Install or update Bondsim on a Mac (Apple silicon) from the latest GitHub release:
#
#   curl -fsSL https://raw.githubusercontent.com/krlberg/bondsim/main/tools/install-mac.sh | sh
#
# A download made with curl is not marked as "downloaded from the internet", so macOS opens
# the app without the Gatekeeper block that a browser download of an un-notarized app gets.
# The file's SHA-256 is checked against the digest GitHub publishes for the release.
#
# BONDSIM_INSTALL_DIR  folder to install into (default /Applications, else ~/Applications)
# BONDSIM_NO_OPEN=1    do not start Bondsim afterwards
set -eu

REPO="krlberg/bondsim"

if [ "$(uname -s)" != "Darwin" ]; then
    echo "This installer is for macOS. Windows and Linux downloads: https://github.com/${REPO}/releases/latest"
    exit 1
fi
if [ "$(uname -m)" != "arm64" ]; then
    echo "The Mac build is for Apple silicon (arm64); this Mac is $(uname -m)."
    echo "Run Bondsim from source instead: https://github.com/${REPO}#run-from-source"
    exit 1
fi

dest="${BONDSIM_INSTALL_DIR:-/Applications}"
if [ ! -w "${dest}" ]; then
    dest="$HOME/Applications"
    mkdir -p "${dest}"
fi

echo "Looking up the latest Bondsim release..."
json="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest")"
# JavaScript for Automation is part of every macOS, so no Python or jq is needed
info="$(osascript -l JavaScript -e '
function run(argv) {
    const r = JSON.parse(argv[0]);
    const a = (r.assets || []).find(x => /-macOS-arm64\.zip$/.test(x.name));
    if (!a) return "";
    return [r.tag_name, a.browser_download_url, (a.digest || "").replace("sha256:", "")].join(" ");
}' "${json}")"
if [ -z "${info}" ]; then
    echo "The latest release has no Mac download yet. See https://github.com/${REPO}/releases"
    exit 1
fi
set -- ${info}
tag="$1"; url="$2"; sha="${3:-}"

tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT
echo "Downloading Bondsim ${tag}..."
curl -fL --progress-bar -o "${tmp}/Bondsim.zip" "${url}"
if [ -n "${sha}" ]; then
    got="$(shasum -a 256 "${tmp}/Bondsim.zip" | cut -d' ' -f1)"
    if [ "${got}" != "${sha}" ]; then
        echo "The download is damaged (checksum does not match). Nothing was installed."
        exit 1
    fi
    echo "Checksum OK."
fi

ditto -x -k "${tmp}/Bondsim.zip" "${tmp}/new"
if pgrep -xq Bondsim; then
    echo "Quitting the running Bondsim..."
    osascript -e 'tell application "Bondsim" to quit' >/dev/null 2>&1 || true
    sleep 2
fi
rm -rf "${dest}/Bondsim.app"
ditto "${tmp}/new/Bondsim.app" "${dest}/Bondsim.app"
xattr -dr com.apple.quarantine "${dest}/Bondsim.app" 2>/dev/null || true
echo "Installed Bondsim ${tag} in ${dest}/Bondsim.app"

if [ -z "${BONDSIM_NO_OPEN:-}" ]; then
    open "${dest}/Bondsim.app"
fi
