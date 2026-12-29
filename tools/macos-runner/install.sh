#!/bin/bash
# Installs, or removes, the watcher that runs the macOS job of your own pull requests on this Mac when GitHub has no runner for
# it (docs/adr/0065).
#   tools/macos-runner/install.sh [owner/name]    default: the repository of this checkout
#   tools/macos-runner/install.sh --uninstall
# launchd starts it with the session of the user, then every minute; no process stays between two looks.
set -euo pipefail

label="dev.localmind.macos-runner"
target="$HOME/.localmind-runner"   # no space: the runner does not quote the path of its hook. A copy: another branch checked out does not change what runs
plist="$HOME/Library/LaunchAgents/$label.plist"
source="$(cd "$(dirname "$0")" && pwd)"

# bootout returns before the watcher is gone: it may first give back the job it was serving.
stop() {
    launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
    for _ in $(seq 1 95); do
        launchctl print "gui/$(id -u)/$label" >/dev/null 2>&1 || return 0
        sleep 2
    done
    echo "the watcher does not stop"
    exit 1
}

if [ "${1:-}" = --uninstall ] && [ -f "$plist" ]; then
    repo="$(plutil -extract EnvironmentVariables.LOCALMIND_RUNNER_REPO raw "$plist")"
    owner="$(plutil -extract EnvironmentVariables.LOCALMIND_RUNNER_OWNER raw "$plist")"
    # A job it was serving stops here, and one that had not started goes back to the hosted runners.
    stop
    for _ in $(seq 1 60); do
        LOCALMIND_RUNNER_REPO="$repo" LOCALMIND_RUNNER_OWNER="$owner" "$target/serve.sh" --clean || true
        [ -f "$target/state" ] || [ -f "$target/lock" ] || break
        sleep 3
    done
    if [ -f "$target/state" ]; then echo "the job it was serving could not be given back, see $target/serve.log"; exit 1; fi
    rm -f "$plist"
    rm -rf "$target"
    echo "removed"
    exit 0
elif [ "${1:-}" = --uninstall ]; then
    echo "not installed"
    exit 0
fi
stop

[ "$(uname -sm)" = "Darwin arm64" ] || { echo "the macOS job needs an Apple Silicon Mac"; exit 1; }
gh="$(command -v gh)" || { echo "gh is needed: brew install gh"; exit 1; }
repo="${1:-$(cd "$source" && gh repo view --json nameWithOwner --jq .nameWithOwner)}"
[ "$(gh api "repos/$repo" --jq .permissions.admin)" = true ] || { echo "gh needs admin rights on $repo to register a runner"; exit 1; }

owner="$(gh api user --jq .login)"   # the only one it works for

mkdir -p "$target" "$(dirname "$plist")"
install -m 755 "$source/serve.sh" "$target/serve.sh"
cat >"$plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>$label</string>
    <key>ProgramArguments</key><array><string>/bin/bash</string><string>$target/serve.sh</string></array>
    <key>EnvironmentVariables</key><dict>
        <key>PATH</key><string>$(dirname "$gh"):/usr/bin:/bin:/usr/sbin:/sbin</string>
        <key>LOCALMIND_RUNNER_REPO</key><string>$repo</string>
        <key>LOCALMIND_RUNNER_OWNER</key><string>$owner</string>
    </dict>
    <key>RunAtLoad</key><true/>
    <key>StartInterval</key><integer>60</integer>
    <key>ExitTimeOut</key><integer>180</integer>
    <key>StandardOutPath</key><string>$target/serve.log</string>
    <key>StandardErrorPath</key><string>$target/serve.log</string>
</dict>
</plist>
PLIST
plutil -lint -s "$plist"
launchctl bootstrap "gui/$(id -u)" "$plist"
echo "installed for the pull requests of $owner on $repo; what it does is in $target/serve.log"
