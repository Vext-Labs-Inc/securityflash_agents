#!/bin/bash
# =============================================================================
# VEXT Kali Desktop Agent — Entrypoint
# Starts the desktop environment, then launches the agent.
# =============================================================================
set -e

# Defaults
export VNC_PASSWORD="${VNC_PASSWORD:-vextdesktop}"
export AGENT_SCOPE_JSON="${AGENT_SCOPE_JSON:-[]}"
export NOVNC_DIR="${NOVNC_DIR:-/usr/share/novnc}"
export DISPLAY=:99

echo "[entrypoint] Starting VEXT Kali Desktop Agent"
echo "[entrypoint] VNC port: 5900, noVNC port: 6080, proxy port: 8080"
echo "[entrypoint] Agent specialty: ${AGENT_SPECIALTY:-desktop_generic}"

# Ensure X11 socket directory exists and is writable
mkdir -p /tmp/.X11-unix
chmod 1777 /tmp/.X11-unix

# Ensure .Xauthority is writable
touch /app/.Xauthority
chmod 600 /app/.Xauthority

# --- Start supervisord (Xvfb, VNC, noVNC, mitmproxy) ---
echo "[entrypoint] Starting desktop services via supervisord..."
supervisord -c /etc/supervisor/conf.d/kali-desktop.conf &
SUPERVISOR_PID=$!

# Wait for Xvfb to be ready (check X11 socket file existence)
echo "[entrypoint] Waiting for Xvfb display :99..."
MAX_WAIT=60
WAITED=0
while [ ! -e /tmp/.X11-unix/X99 ]; do
    sleep 0.5
    WAITED=$((WAITED + 1))
    if [ "$WAITED" -ge "$MAX_WAIT" ]; then
        echo "[entrypoint] WARNING: Xvfb socket not found after ${MAX_WAIT}x0.5s"
        echo "[entrypoint] Supervisord log:"
        cat /tmp/supervisord.log 2>/dev/null || true
        echo "[entrypoint] Xvfb error log:"
        cat /tmp/xvfb.err 2>/dev/null || true
        echo "[entrypoint] Continuing without desktop — falling back to CLI-only mode"
        break
    fi
done
if [ -e /tmp/.X11-unix/X99 ]; then
    echo "[entrypoint] Xvfb ready (waited ${WAITED}x0.5s)"
fi

# Wait for VNC to be ready
echo "[entrypoint] Waiting for x11vnc on port 5900..."
MAX_WAIT=20
WAITED=0
while ! nc -z localhost 5900 2>/dev/null; do
    sleep 0.5
    WAITED=$((WAITED + 1))
    if [ "$WAITED" -ge "$MAX_WAIT" ]; then
        echo "[entrypoint] WARNING: x11vnc not ready after ${MAX_WAIT}s, continuing anyway"
        break
    fi
done
echo "[entrypoint] VNC ready"

# Set up iptables scope enforcement (defense-in-depth)
# Force all outbound HTTP/HTTPS through mitmproxy
if command -v iptables &>/dev/null; then
    echo "[entrypoint] Setting up iptables scope enforcement..."
    # Redirect outbound HTTP(S) to mitmproxy (except from mitmproxy itself)
    iptables -t nat -A OUTPUT -p tcp --dport 80 -m owner ! --uid-owner root -j REDIRECT --to-port 8080 2>/dev/null || \
        echo "[entrypoint] WARNING: iptables redirect failed (may need NET_ADMIN capability)"
    iptables -t nat -A OUTPUT -p tcp --dport 443 -m owner ! --uid-owner root -j REDIRECT --to-port 8080 2>/dev/null || \
        echo "[entrypoint] WARNING: iptables redirect for 443 failed"
fi

# --- Launch the agent ---
echo "[entrypoint] Starting autonomous agent..."
exec python3 -m apps.unified_agent.autonomous_entrypoint
