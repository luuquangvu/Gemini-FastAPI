#!/bin/sh
# Prepare writable data directories and drop root before starting the app.
set -eu

# Fixed unprivileged identity. Never adopt the owner of a host bind mount: that
# owner can be a privileged host account (often root) and reusing it would keep,
# rather than drop, privileges inside the container.
APP_UID=10000
APP_GID=10000
APP_HOME=/home/app
export APP_UID APP_GID APP_HOME

# The storage and cache locations are configurable, so resolve the effective paths
# instead of assuming they all live under /app/data. When this runs as root it also
# fixes ownership; when the container is already unprivileged it reports any path
# that is not writable.
python /usr/local/bin/docker-prepare-dirs.py

# Give the BotGuard sidecar a virtual display so its default "auto" mode can fall
# back from headless Chrome to headful Chrome under Xvfb. Set
# GEMINI_BOTGUARD_HEADLESS=true to force headless-only mode without starting Xvfb;
# an existing DISPLAY is also left untouched.
if [ -z "${DISPLAY:-}" ] \
    && [ "${GEMINI_BOTGUARD_HEADLESS:-auto}" != "true" ] \
    && command -v xvfb-run >/dev/null 2>&1; then
    case "${1:-}" in
        xvfb-run|*/xvfb-run) ;;
        *)
            set -- xvfb-run -a -s "-screen 0 1280x1024x24 -nolisten tcp" "$@"
            ;;
    esac
fi

# An explicit unprivileged container user (docker run --user) is honored as-is.
# It cannot chown the mounts, but it can still refuse setuid/file-capability
# escalation on the next exec.
if [ "$(id -u)" -ne 0 ]; then
    if [ -z "${HOME:-}" ] || [ ! -w "${HOME}" ]; then
        export HOME="$APP_HOME"
    fi
    exec /usr/bin/setpriv --no-new-privs "$@"
fi

# setpriv changes UID/GID without updating HOME, so point Chrome/crashpad at
# the writable runtime home before dropping privileges.
export HOME="$APP_HOME"
exec /usr/bin/setpriv \
    --reuid="$APP_UID" \
    --regid="$APP_GID" \
    --clear-groups \
    --bounding-set=-all \
    --no-new-privs \
    "$@"
