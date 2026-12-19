#!/bin/bash
# Agent entrypoint wrapper — installs mitmproxy CA cert before starting the agent.
# The mitmproxy sidecar generates its CA cert into /mitm-data/.mitmproxy/ on startup.
# We wait for it, install into system trust + Python certifi, then exec the agent.

set -e

CERT_PATH="/mitm-data/.mitmproxy/mitmproxy-ca-cert.pem"

if [ "${MITMPROXY_SIDECAR_ENABLED}" = "true" ]; then
    echo "[entrypoint] Waiting for mitmproxy CA cert..."
    for i in $(seq 1 20); do
        if [ -f "$CERT_PATH" ]; then
            break
        fi
        sleep 0.5
    done

    if [ -f "$CERT_PATH" ]; then
        echo "[entrypoint] Installing mitmproxy CA cert into trust stores"
        # System trust (Debian/Ubuntu) — may fail if running as non-root
        cp "$CERT_PATH" /usr/local/share/ca-certificates/mitmproxy-ca.crt 2>/dev/null && \
            update-ca-certificates 2>/dev/null || true

        # Python certifi trust (requests, httpx, etc.)
        CERTIFI_PATH=$(python3 -c "import certifi; print(certifi.where())" 2>/dev/null || echo "")
        if [ -n "$CERTIFI_PATH" ] && [ -f "$CERTIFI_PATH" ]; then
            cat "$CERT_PATH" >> "$CERTIFI_PATH" 2>/dev/null || true
        fi

        # Fallback: set REQUESTS_CA_BUNDLE to combined bundle if certifi failed
        if [ -n "$CERTIFI_PATH" ] && [ -f "$CERTIFI_PATH" ]; then
            # Check if the cert was appended successfully
            if ! grep -q "mitmproxy" "$CERTIFI_PATH" 2>/dev/null; then
                # Create combined bundle in writable location
                COMBINED="/tmp/combined-ca-bundle.crt"
                cat "$CERTIFI_PATH" "$CERT_PATH" > "$COMBINED" 2>/dev/null || true
                if [ -f "$COMBINED" ]; then
                    export SSL_CERT_FILE="$COMBINED"
                    export REQUESTS_CA_BUNDLE="$COMBINED"
                fi
            fi
        fi

        # Node.js (if present)
        export NODE_EXTRA_CA_CERTS="$CERT_PATH"

        echo "[entrypoint] CA cert installed"
    else
        echo "[entrypoint] WARNING: mitmproxy CA cert not found after 10s, proceeding without"
    fi
fi

# Exec the actual agent entrypoint
exec python -m "$@"
