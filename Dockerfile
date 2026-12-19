FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
# libpcap-dev required for naabu port scanner
# nmap, masscan for network scanning
# hydra, john for password attacks
# whois, dnsutils for recon
RUN apt-get update && apt-get install -y \
    gcc \
    postgresql-client \
    git \
    curl \
    unzip \
    libpcap-dev \
    nmap \
    masscan \
    ruby \
    ruby-dev \
    libffi-dev \
    build-essential \
    hydra \
    whois \
    dnsutils \
    netcat-openbsd \
    wget \
    jq \
    perl \
    libnet-ssleay-perl \
    libio-socket-ssl-perl \
    bsdextrautils \
    && rm -rf /var/lib/apt/lists/*

# Install common wordlists for gobuster/ffuf/dirb
RUN mkdir -p /usr/share/wordlists/dirb /usr/share/wordlists/discovery && \
    curl -sL https://raw.githubusercontent.com/v0re/dirb/master/wordlists/common.txt \
      -o /usr/share/wordlists/dirb/common.txt && \
    curl -sL https://raw.githubusercontent.com/v0re/dirb/master/wordlists/big.txt \
      -o /usr/share/wordlists/dirb/big.txt && \
    curl -sL https://raw.githubusercontent.com/danielmiessler/SecLists/master/Discovery/Web-Content/raft-medium-directories.txt \
      -o /usr/share/wordlists/discovery/raft-medium-directories.txt && \
    wc -l /usr/share/wordlists/dirb/common.txt

# Install Nikto manually (not in default repos)
RUN git clone https://github.com/sullo/nikto.git /opt/nikto && \
    ln -s /opt/nikto/program/nikto.pl /usr/local/bin/nikto && \
    chmod +x /opt/nikto/program/nikto.pl

# Install Go for Go-based security tools
ENV GO_VERSION=1.21.6
RUN curl -sL https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz | tar -C /usr/local -xzf - && \
    ln -s /usr/local/go/bin/go /usr/local/bin/go && \
    ln -s /usr/local/go/bin/gofmt /usr/local/bin/gofmt
ENV PATH="/root/go/bin:${PATH}"

# Install Go-based security tools (recon + fuzzing + secrets)
RUN go install github.com/ffuf/ffuf/v2@latest && \
    go install github.com/OJ/gobuster/v3@latest && \
    go install github.com/lc/gau/v2/cmd/gau@latest && \
    go install github.com/tomnomnom/waybackurls@latest && \
    go install github.com/jaeles-project/gospider@latest && \
    go install github.com/hakluke/hakrawler@latest && \
    go install github.com/owasp-amass/amass/v4/...@master && \
    # XSS scanner
    go install github.com/hahwul/dalfox/v2@latest && \
    # CRLF injection scanner
    go install github.com/dwisiswant0/crlfuzz/cmd/crlfuzz@latest && \
    # Verify installations (just check binaries exist)
    which ffuf gobuster gau waybackurls gospider hakrawler amass dalfox crlfuzz && \
    # Copy Go binaries to /usr/local/bin for stable PATH resolution
    cp /root/go/bin/* /usr/local/bin/ 2>/dev/null || true

# Install RustScan (fast port scanner)
RUN curl -sL https://github.com/RustScan/RustScan/releases/download/2.1.1/rustscan_2.1.1_amd64.deb -o /tmp/rustscan.deb && \
    dpkg -i /tmp/rustscan.deb || apt-get install -f -y && \
    rm /tmp/rustscan.deb

# Install WPScan (WordPress scanner)
RUN gem install wpscan --no-document

# Install testssl.sh (SSL/TLS testing)
RUN git clone --depth 1 https://github.com/drwetter/testssl.sh.git /opt/testssl && \
    chmod +x /opt/testssl/testssl.sh && \
    ln -s /opt/testssl/testssl.sh /usr/local/bin/testssl

# Install ProjectDiscovery security tools (naabu, subfinder, katana, httpx, dnsx, nuclei)
# Using pre-built binaries for faster builds
# Note: -o flag on unzip overwrites files without prompting (LICENSE.md appears in multiple zips)
RUN mkdir -p /tmp/pd-tools && cd /tmp/pd-tools && \
    # httpx - HTTP toolkit
    curl -sL https://github.com/projectdiscovery/httpx/releases/download/v1.6.0/httpx_1.6.0_linux_amd64.zip -o httpx.zip && \
    unzip -o -q httpx.zip && mv httpx /usr/local/bin/ && \
    # subfinder - subdomain enumeration
    curl -sL https://github.com/projectdiscovery/subfinder/releases/download/v2.6.3/subfinder_2.6.3_linux_amd64.zip -o subfinder.zip && \
    unzip -o -q subfinder.zip && mv subfinder /usr/local/bin/ && \
    # naabu - port scanner
    curl -sL https://github.com/projectdiscovery/naabu/releases/download/v2.3.0/naabu_2.3.0_linux_amd64.zip -o naabu.zip && \
    unzip -o -q naabu.zip && mv naabu /usr/local/bin/ && \
    # katana - web crawler
    curl -sL https://github.com/projectdiscovery/katana/releases/download/v1.0.5/katana_1.0.5_linux_amd64.zip -o katana.zip && \
    unzip -o -q katana.zip && mv katana /usr/local/bin/ && \
    # dnsx - DNS toolkit
    curl -sL https://github.com/projectdiscovery/dnsx/releases/download/v1.2.1/dnsx_1.2.1_linux_amd64.zip -o dnsx.zip && \
    unzip -o -q dnsx.zip && mv dnsx /usr/local/bin/ && \
    # nuclei - vulnerability scanner
    curl -sL https://github.com/projectdiscovery/nuclei/releases/download/v3.1.4/nuclei_3.1.4_linux_amd64.zip -o nuclei.zip && \
    unzip -o -q nuclei.zip && mv nuclei /usr/local/bin/ && \
    # Cleanup
    cd / && rm -rf /tmp/pd-tools && \
    # Verify installations
    httpx -version && subfinder -version && naabu -version && katana -version && dnsx -version && nuclei -version

# Download nuclei templates at build time (11k+ templates)
RUN nuclei -update-templates 2>/dev/null || true

# Install Trivy (supply chain / dependency / container scanner)
RUN curl -sfL https://raw.githubusercontent.com/aquasecurity/trivy/main/contrib/install.sh | sh -s -- -b /usr/local/bin v0.50.1 && \
    trivy --version

# Install TruffleHog (secret detection in repos/responses)
RUN curl -sSfL https://raw.githubusercontent.com/trufflesecurity/trufflehog/main/scripts/install.sh | sh -s -- -b /usr/local/bin && \
    trufflehog --version || true

# Install Kiterunner (API endpoint brute-forcing)
RUN curl -sL https://github.com/assetnote/kiterunner/releases/download/v1.0.2/kiterunner_1.0.2_linux_amd64.tar.gz | tar -C /usr/local/bin -xzf - kr && \
    chmod +x /usr/local/bin/kr && \
    kr --version || true

# Optionally install NeuroSploit (can be disabled with build arg)
ARG INSTALL_NEUROSPLOIT=true
RUN if [ "$INSTALL_NEUROSPLOIT" = "true" ]; then \
    git clone https://github.com/CyberSecurityUP/NeuroSploit.git /opt/neurosploit && \
    cd /opt/neurosploit && \
    pip install --no-cache-dir -r requirements.txt && \
    chmod +x neurosploit.py && \
    echo "NeuroSploit installed at /opt/neurosploit"; \
    else \
    echo "NeuroSploit installation skipped"; \
    fi

# Install Poetry
RUN pip install --no-cache-dir poetry

# Copy dependency files
COPY pyproject.toml poetry.lock* ./

# Install dependencies (no dev dependencies, no root project)
RUN poetry config virtualenvs.create false && \
    poetry install --without dev --no-root --no-interaction --no-ansi

# Install PyTorch CPU-only for Brain policy inference (GNN + Strategist)
# Using pip directly with CPU index to avoid pulling ~2GB CUDA wheels
RUN pip install --no-cache-dir torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu

# Install additional Python pentesting tools
RUN pip install --no-cache-dir \
    sqlmap \
    sslyze \
    arjun \
    wfuzz \
    dirsearch \
    theHarvester \
    dnsrecon \
    sublist3r \
    wafw00f \
    whatweb \
    # SAST code analysis
    semgrep \
    # Smart contract SAST
    slither-analyzer \
    solc-select \
    # Command injection tester
    commix

# Install Solidity compilers for Slither
RUN solc-select install 0.8.20 && \
    solc-select install 0.8.26 && \
    solc-select use 0.8.20

# Install paramspider from GitHub
RUN pip install --no-cache-dir git+https://github.com/devanshbatham/ParamSpider.git

# Install LinkFinder for JS endpoint extraction
RUN git clone --depth 1 https://github.com/GerbenJavado/LinkFinder.git /opt/linkfinder && \
    cd /opt/linkfinder && pip install --no-cache-dir -r requirements.txt 2>/dev/null || true && \
    chmod +x linkfinder.py && \
    ln -s /opt/linkfinder/linkfinder.py /usr/local/bin/linkfinder

# Install jwt_tool for JWT attack testing
RUN git clone --depth 1 https://github.com/ticarpi/jwt_tool.git /opt/jwt_tool && \
    cd /opt/jwt_tool && pip install --no-cache-dir -r requirements.txt && \
    chmod +x jwt_tool.py && \
    ln -s /opt/jwt_tool/jwt_tool.py /usr/local/bin/jwt_tool

# Install SecretFinder for JS secret extraction
RUN git clone --depth 1 https://github.com/m4ll0k/SecretFinder.git /opt/secretfinder && \
    cd /opt/secretfinder && pip install --no-cache-dir -r requirements.txt 2>/dev/null || true && \
    chmod +x SecretFinder.py

# Install Playwright and Chromium for browser agent
RUN pip install --no-cache-dir playwright && \
    playwright install chromium && \
    playwright install-deps chromium

# Camoufox Firefox deps (libmozgtk.so links to libgtk-3.so.0, Xvfb for headless="virtual")
RUN apt-get update && apt-get install -y --no-install-recommends \
    xvfb \
    libgtk-3-0 \
    libdbus-glib-1-2 \
    libxt6 \
    libasound2 \
    && rm -rf /var/lib/apt/lists/*

# Pre-install Camoufox browser at build time (prevents ~135MB runtime download → OOM)
# camoufox[geoip] for residential proxy geolocation, emunium for behavioral simulation
# Download to both /app/.cache/ and symlink to /root/.cache/ for runtime HOME flexibility
RUN pip install --no-cache-dir "camoufox[geoip]" emunium && \
    HOME=/app python3 -m camoufox fetch && \
    mkdir -p /root/.cache && \
    ln -sf /app/.cache/camoufox /root/.cache/camoufox && \
    echo "Camoufox pre-installed successfully"

# Cache-bust: always re-copy application code on every build
ARG CACHE_BUST=0
COPY . .

# VEXT Brain v2: bake trained policy models into image (51MB)
COPY models/vext-brain-v1/ /models/vext-brain-v1/

# Make entrypoint executable
RUN chmod +x entrypoint.py

# Run agent worker (no HTTP server needed)
CMD ["python", "entrypoint.py"]
