FROM ghcr.io/astral-sh/uv:python3.14-trixie-slim AS builder

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

COPY pyproject.toml uv.lock package.json package-lock.json ./

# Install Node.js LTS from NodeSource in both stages for a version newer than
# Debian stable; NodeSource's nodejs package bundles npm and conflicts with
# Debian's separate npm package.
RUN --mount=type=cache,target=/var/cache/apt,id=apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,id=aptlib,sharing=locked \
    <<EOF
set -eux
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl git
install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key \
	-o /etc/apt/keyrings/nodesource.asc
chmod 0644 /etc/apt/keyrings/nodesource.asc
cat > /etc/apt/sources.list.d/nodesource.sources <<SOURCES
Types: deb
URIs: https://deb.nodesource.com/node_26.x
Suites: nodistro
Components: main
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/nodesource.asc
SOURCES
apt-get update
apt-get install -y --no-install-recommends nodejs
EOF
RUN --mount=type=cache,target=/root/.cache/uv <<EOF
set -eux
uv sync --locked --no-install-project --no-default-groups
EOF
RUN --mount=type=cache,target=/root/.npm <<EOF
set -eux
npm ci --omit=dev --no-audit --no-fund
EOF

FROM python:3.14-slim-trixie AS runtime

# The entrypoint starts as root only to fix ownership of data/cache bind mounts,
# then always drops to the fixed unprivileged account (10000:10000) before
# exec'ing the application. It never adopts the host mount owner.
# tally ignore=hadolint/DL3002
USER root

WORKDIR /app

RUN --mount=type=cache,target=/var/cache/apt,id=apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,id=aptlib,sharing=locked \
    <<EOF
set -eux
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl
install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://dl.google.com/linux/linux_signing_key.pub \
	-o /etc/apt/keyrings/google-chrome.asc
curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key \
	-o /etc/apt/keyrings/nodesource.asc
chmod 0644 /etc/apt/keyrings/google-chrome.asc \
	/etc/apt/keyrings/nodesource.asc
cat > /etc/apt/sources.list.d/google-chrome.sources <<SOURCES
Types: deb
URIs: https://dl.google.com/linux/chrome/deb/
Suites: stable
Components: main
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/google-chrome.asc
SOURCES
cat > /etc/apt/sources.list.d/nodesource.sources <<SOURCES
Types: deb
URIs: https://deb.nodesource.com/node_26.x
Suites: nodistro
Components: main
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/nodesource.asc
SOURCES
apt-get update
apt-get install -y --no-install-recommends \
	tini nodejs google-chrome-stable fonts-liberation xvfb xauth
rm -rf /var/lib/apt/lists/*
groupadd --gid 10000 app
useradd --uid 10000 --gid app --home-dir /home/app --create-home \
	--shell /usr/sbin/nologin app
mkdir -p /app/cache /app/data
chown app:app /app/cache /app/data
EOF

ENV PATH="/app/.venv/bin:$PATH" \
    HOME=/home/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    GEMINI_COOKIE_PATH=/app/cache \
    GEMINI_BOTGUARD_NODE_PATH=/app/node_modules \
    GEMINI_BOTGUARD_CHROME=/usr/bin/google-chrome-stable \
    GEMINI_BOTGUARD_HEADLESS=auto

COPY --from=builder /app/.venv .venv/
COPY --from=builder /app/node_modules node_modules/
COPY app/ app/
COPY config/ config/
COPY run.py run.py
COPY --chmod=0755 docker/entrypoint.sh /usr/local/bin/docker-entrypoint.sh
COPY --chmod=0755 docker/healthcheck.sh /usr/local/bin/docker-healthcheck.sh
COPY --chmod=0755 docker/prepare-dirs.py /usr/local/bin/docker-prepare-dirs.py

EXPOSE 8000

HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=10m \
    --retries=3 \
    CMD ["/usr/local/bin/docker-healthcheck.sh"]

ENTRYPOINT ["/usr/bin/tini", "-g", "--", "/usr/local/bin/docker-entrypoint.sh"]

CMD ["python", "run.py"]
