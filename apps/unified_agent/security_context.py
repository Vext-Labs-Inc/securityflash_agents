"""
Security context and vulnerability enrichment for browser agents.

Provides CVE/CWE/CVSS context to help agents identify and classify vulnerabilities.
"""

from typing import Dict, Any, Optional

# Compact security context for agent prompts
SECURITY_CONTEXT_COMPACT = """
## Common Vulnerability Types

### Injection Flaws (CWE-74)
- SQL Injection (CWE-89): Look for database error signals and anomalous responses
- XSS Reflected (CWE-79): Identify reflection context and encoding behavior
- XSS Stored (CWE-79): Identify stored reflection points and render paths
- Command Injection (CWE-78): Look for unsafe command composition signals
- LDAP Injection (CWE-90): Look for unsafe directory query composition signals

### Authentication Flaws (CWE-287)
- Weak passwords, missing MFA, session fixation
- Insecure password reset flows

### Access Control (CWE-284)
- IDOR: Map access boundaries using in-scope identifiers
- Privilege escalation: Validate function-level access controls
- Missing function-level access control

### Security Misconfigurations (CWE-16)
- Default credentials, verbose errors, directory listing
- Missing security headers (CSP, X-Frame-Options, etc.)
- Exposed admin interfaces, debug endpoints

### Sensitive Data Exposure (CWE-200)
- Unencrypted data transmission, weak crypto
- API keys, credentials in responses/source
- PII leakage, verbose error messages

### SSRF (CWE-918)
- Server makes outbound requests to unexpected destinations
- Internal service access, cloud metadata endpoints

### File Upload (CWE-434)
- Unrestricted file types, path traversal
- Executable uploads, content-type bypass

## OWASP Top 10 (2021) — Primary Testing Framework

A01: Broken Access Control — IDOR, privilege escalation, forced browsing, CORS misconfig, directory traversal
A02: Cryptographic Failures — cleartext secrets, weak TLS, broken hashing (MD5/SHA1), exposed backup/config files
A03: Injection — SQLi, NoSQLi, XSS, OS command injection, LDAP, XPath, SSTI, header injection
A04: Insecure Design — business logic flaws, missing rate limits, predictable resource IDs, insufficient anti-automation
A05: Security Misconfiguration — default credentials, verbose errors, unnecessary features, missing headers, open cloud storage
A06: Vulnerable & Outdated Components — outdated libraries with known CVEs, unpatched frameworks, exposed version info
A07: Identification & Authentication Failures — credential stuffing, weak passwords, session fixation, missing MFA
A08: Software & Data Integrity Failures — insecure deserialization, unsigned updates, CI/CD pipeline attacks
A09: Security Logging & Monitoring Failures — missing audit trails, log injection, unmonitored admin actions
A10: Server-Side Request Forgery (SSRF) — internal service access, cloud metadata (169.254.169.254), port scanning

## MITRE ATT&CK for Enterprise — Web Application Attack Mapping

### Reconnaissance (TA0043)
- T1595: Active Scanning
  - T1595.001: Scanning IP Blocks (port scanning, service enumeration)
  - T1595.002: Vulnerability Scanning (automated vuln scanners, fuzzing)
  - T1595.003: Wordlist Scanning (directory brute force, file enumeration)
- T1592: Gather Victim Host Information
  - T1592.004: Client Configurations (browser fingerprinting, feature detection)
- T1589: Gather Victim Identity Information
  - T1589.001: Credentials (credential dumps, paste sites, breach databases)
  - T1589.002: Email Addresses (harvesting from pages, OSINT)
- T1590: Gather Victim Network Information
  - T1590.005: IP Addresses (reverse DNS, subdomain enumeration)
  - T1590.006: Network Security Appliances (WAF detection, CDN fingerprinting)
- T1593: Search Open Websites/Domains
  - T1593.001: Social Media (employee profiling, technology stack leaks)
  - T1593.002: Search Engines (Google dorking, cached pages, indexed admin panels)
  - T1593.003: Code Repositories (GitHub/GitLab secrets, exposed .git directories)
- T1596: Search Open Technical Databases
  - T1596.001: DNS/Passive DNS (subdomain discovery, zone transfers)
  - T1596.002: WHOIS (registrant info, infrastructure mapping)
  - T1596.003: Digital Certificates (CT logs, certificate transparency)
  - T1596.005: Scan Databases (Shodan, Censys, ZoomEye for exposed services)
- T1597: Search Closed Sources
  - T1597.001: Threat Intel Vendors (known CVEs for target technology stack)

### Resource Development (TA0042)
- T1583: Acquire Infrastructure
  - T1583.001: Domains (typosquatting, homograph attacks, phishing domains)
  - T1583.006: Web Services (attacker-controlled callback servers, Burp Collaborator)
- T1587: Develop Capabilities
  - T1587.001: Malware (custom XSS payloads, polyglot files, WAF bypass scripts)
  - T1587.004: Exploits (0-day/n-day exploit development, PoC weaponization)
- T1588: Obtain Capabilities
  - T1588.005: Exploits (public exploit databases: ExploitDB, CVE PoCs, Metasploit modules)
  - T1588.006: Vulnerabilities (CVE databases, NVD, vendor advisories)

### Initial Access (TA0001)
- T1190: Exploit Public-Facing Application
  - SQL Injection (union, blind, error-based, time-based, stacked queries)
  - Remote Code Execution (deserialization, SSTI, expression language injection)
  - File Upload (unrestricted types, path traversal, double extensions, null bytes)
  - XML External Entity (XXE) injection (file read, SSRF, DoS)
  - Server-Side Request Forgery (SSRF) to internal services
  - HTTP Request Smuggling (CL.TE, TE.CL, TE.TE desync attacks)
  - GraphQL injection (introspection, batch queries, nested query DoS)
  - NoSQL injection (MongoDB operators, JSON injection)
  - LDAP injection (authentication bypass, directory enumeration)
  - XPath injection (authentication bypass, data extraction)
  - Header injection (host header poisoning, CRLF injection)
  - WebSocket hijacking (cross-site WebSocket hijacking, origin bypass)
- T1078: Valid Accounts
  - T1078.001: Default Accounts (admin/admin, root/root, test/test, guest/guest)
  - T1078.002: Domain Accounts (Active Directory credentials, NTLM relay)
  - T1078.003: Local Accounts (application-specific accounts, service accounts)
  - T1078.004: Cloud Accounts (AWS/GCP/Azure keys, STS tokens, IAM roles)
- T1189: Drive-by Compromise
  - Stored XSS delivering malicious payloads to other users
  - Malicious redirects via open redirect chains
  - Watering hole via compromised third-party scripts
- T1195: Supply Chain Compromise
  - T1195.001: Compromise Software Dependencies (malicious npm/pip packages)
  - T1195.002: Compromise Software Supply Chain (CDN poisoning, dependency confusion)

### Execution (TA0002)
- T1059: Command and Scripting Interpreter
  - T1059.001: PowerShell (via command injection on Windows targets)
  - T1059.003: Windows Command Shell (cmd.exe injection)
  - T1059.004: Unix Shell (bash/sh command injection, backtick injection)
  - T1059.005: Visual Basic (VBScript injection in legacy apps)
  - T1059.006: Python (pickle deserialization, eval injection, SSTI)
  - T1059.007: JavaScript (Node.js code injection, prototype pollution → RCE)
  - T1059.009: Cloud API (AWS CLI via SSRF, GCP metadata to cloud shell)
- T1203: Exploitation for Client Execution
  - XSS (reflected, stored, DOM-based, mutation XSS, template injection)
  - CSRF (state-changing requests, form auto-submission, image tag abuse)
  - Clickjacking (UI redressing, frame overlay, cursor hijacking)
  - CSS injection (data exfiltration via CSS selectors, keylogging)
  - Dangling markup injection (attribute injection, base tag hijacking)
- T1204: User Execution
  - T1204.001: Malicious Link (phishing via open redirect, OAuth token theft)
  - T1204.002: Malicious File (uploaded files triggering server-side processing)
  - T1204.003: Malicious Image (image tragick, SVG XSS, EXIF injection)
- T1047: Windows Management Instrumentation (via command injection → WMI)

### Persistence (TA0003)
- T1505: Server Software Component
  - T1505.003: Web Shell (PHP/JSP/ASPX shells via file upload, writable web root)
  - T1505.004: IIS Components (malicious ISAPI filters, HTTP modules)
- T1136: Create Account
  - T1136.001: Local Account (self-registration bypass, mass registration)
  - T1136.002: Domain Account (admin panel → create new admin user)
  - T1136.003: Cloud Account (IAM user creation via stolen keys)
- T1098: Account Manipulation
  - T1098.001: Additional Cloud Credentials (adding API keys, access keys)
  - T1098.005: Device Registration (MFA device manipulation)
  - Password reset abuse (predictable tokens, email interception)
  - Role/permission escalation (changing user role to admin)
- T1053: Scheduled Task/Job
  - T1053.003: Cron (via command injection → persistent cron job)
  - T1053.007: Container Orchestration Job (K8s CronJob creation)
- T1556: Modify Authentication Process
  - T1556.001: Domain Controller Auth (LDAP injection → auth bypass)
  - T1556.006: Multi-Factor Authentication (MFA bypass, MFA fatigue)
  - Session fixation (forcing known session ID)
  - JWT manipulation (algorithm confusion, key exposure, none algorithm)
- T1137: Office Application Startup (macro injection in uploaded documents)
- T1574: Hijack Execution Flow
  - T1574.001: DLL Search Order Hijacking (via file upload on Windows)
  - T1574.006: Dynamic Linker Hijacking (LD_PRELOAD via env injection)

### Privilege Escalation (TA0004)
- T1068: Exploitation for Privilege Escalation
  - IDOR to admin resources (horizontal → vertical privilege escalation)
  - Role/parameter tampering (isAdmin=true, role=admin in requests)
  - JWT claim manipulation (changing user ID, role, or permissions)
  - Mass assignment (binding extra parameters: role, isAdmin, balance)
  - GraphQL mutation authorization bypass
  - API versioning bypass (v1 has no auth, v2 does → use v1)
- T1078: Valid Accounts (reuse of discovered high-privilege credentials)
  - T1078.001: Default Accounts (admin/admin, root/toor, test/test)
  - T1078.004: Cloud Accounts (AWS root keys, service account tokens)
- T1548: Abuse Elevation Control Mechanism
  - T1548.002: Bypass User Account Control (via command injection on Windows)
  - T1548.003: Sudo/Sudoers (sudo without password via command injection)
- T1134: Access Token Manipulation
  - OAuth token theft via open redirect
  - Bearer token reuse across services
  - Token scope escalation

### Defense Evasion (TA0005)
- T1027: Obfuscated Files or Information
  - T1027.010: Command Obfuscation (WAF bypass: encoding, case variation, comments)
  - Payload encoding (base64, hex, URL encoding, double encoding, unicode)
  - Polyglot payloads (valid in multiple contexts: HTML+JS+SQL)
- T1036: Masquerading
  - T1036.005: Match Legitimate Name (uploads named as legitimate files)
  - T1036.008: Masquerade File Type (double extensions: file.jpg.php)
  - Content-Type manipulation (image/jpeg with PHP content)
- T1070: Indicator Removal
  - T1070.003: Clear Command History (post-exploitation cleanup)
  - T1070.004: File Deletion (removing uploaded web shells)
  - Log injection (injecting fake log entries to cover tracks)
  - Log truncation/rotation abuse
- T1562: Impair Defenses
  - T1562.001: Disable or Modify Tools (disabling WAF rules, CSP bypass)
  - T1562.007: Disable or Modify Cloud Firewall (security group manipulation)
  - CSP bypass techniques (JSONP endpoints, CDN allowlists, base-uri abuse)
  - WAF bypass (chunked encoding, HTTP/2, unicode normalization, HPP)
- T1600: Weaken Encryption
  - SSL stripping (HSTS bypass, mixed content)
  - Cipher downgrade attacks
  - Weak TLS configuration exploitation
- T1218: System Binary Proxy Execution (via command injection → LOLBins)
- T1055: Process Injection
  - T1055.009: Proc Memory (via command injection → memory manipulation)
  - Prototype pollution (JavaScript: __proto__, constructor.prototype)

### Credential Access (TA0006)
- T1110: Brute Force
  - T1110.001: Password Guessing (common passwords, role-based lists)
  - T1110.002: Password Cracking (offline hash cracking of leaked hashes)
  - T1110.003: Password Spraying (one password, many accounts)
  - OTP/MFA brute force (4-6 digit codes, rate limit bypass)
  - API key enumeration (predictable patterns, sequential IDs)
- T1552: Unsecured Credentials
  - T1552.001: Credentials in Files (.env, config.php, wp-config.php, settings.py)
  - T1552.002: Credentials in Registry (via command injection → registry read)
  - T1552.004: Private Keys (exposed SSH keys, TLS private keys, JWT signing keys)
  - T1552.005: Cloud Instance Metadata (169.254.169.254, metadata.google.internal)
  - T1552.007: Container API (K8s secrets, Docker env vars, service account tokens)
  - Backup files (.bak, .old, .swp, .sql, .zip of web root)
  - Source code exposure (.git, .svn, .hg directories, .DS_Store)
  - Debug endpoints (/debug, /phpinfo, /actuator, /_debug, /console)
  - Stack traces and error messages leaking secrets
- T1539: Steal Web Session Cookie
  - XSS → document.cookie exfiltration
  - Session fixation (setting known session ID before auth)
  - Cookie scope abuse (overly broad domain/path scope)
  - Insecure cookie flags (missing HttpOnly, Secure, SameSite)
- T1557: Adversary-in-the-Middle
  - T1557.003: DHCP Spoofing (network-level attacks)
  - SSL stripping and certificate manipulation
  - Proxy interception of API traffic
- T1558: Steal or Forge Kerberos Tickets (via SSRF to Active Directory)
- T1606: Forge Web Credentials
  - T1606.001: Web Cookies (session cookie forgery, predictable session IDs)
  - T1606.002: SAML Tokens (signature wrapping, assertion manipulation)
  - JWT forgery (none algorithm, HMAC/RSA confusion, key injection)
  - OAuth token forging (redirect_uri manipulation, scope escalation)
  - Password reset token prediction (sequential, timestamp-based, weak PRNG)

### Discovery (TA0007)
- T1087: Account Discovery
  - T1087.001: Local Account (user enumeration via login, registration, password reset)
  - T1087.002: Domain Account (LDAP query injection for user listing)
  - T1087.004: Cloud Account (AWS IAM enumeration via SSRF)
  - Username harvesting (timing attacks, response difference analysis)
  - Email enumeration (registration, password reset, invite flows)
  - Admin user identification (default admin paths, user ID=1)
- T1083: File and Directory Discovery
  - Directory brute force (dirbuster, gobuster, feroxbuster wordlists)
  - Backup file discovery (.bak, .old, .tmp, .swp, ~, .orig)
  - Source control exposure (.git/HEAD, .svn/entries, .hg/)
  - Configuration files (web.config, .htaccess, crossdomain.xml, robots.txt)
  - Environment files (.env, .env.production, .env.local, .env.backup)
  - Log files (/var/log/*, application logs, error logs, access logs)
  - Temporary files (/tmp/, upload directories, cache directories)
  - IDE/editor files (.idea/, .vscode/, .project, *.sublime-project)
- T1046: Network Service Scanning
  - Internal port scanning via SSRF (127.0.0.1:1-65535)
  - Service fingerprinting (HTTP headers, error pages, response patterns)
  - Technology stack identification (X-Powered-By, Server header, cookies)
  - API endpoint discovery (Swagger/OpenAPI, GraphQL introspection, WADL)
  - WebSocket endpoint discovery
- T1518: Software Discovery
  - T1518.001: Security Software Discovery (WAF detection, IDS fingerprinting)
  - Framework detection (Rails, Django, Laravel, Spring, Express signatures)
  - CMS identification (WordPress, Drupal, Joomla version detection)
  - Plugin/module enumeration (WordPress plugins, Drupal modules)
  - JavaScript library detection (Wappalyzer, retire.js for vulnerable libs)
- T1580: Cloud Infrastructure Discovery
  - Cloud provider identification (AWS, GCP, Azure response headers)
  - S3 bucket enumeration (bucket brute force, misconfigured ACLs)
  - Cloud function discovery (Lambda URLs, Cloud Run endpoints)
  - Container registry exposure (Docker Hub, ECR, GCR public images)
- T1538: Cloud Service Dashboard (admin panels via SSRF or credential reuse)
- T1016: System Network Configuration Discovery (via SSRF or command injection)
- T1082: System Information Discovery (via error messages, headers, API responses)

### Lateral Movement (TA0008)
- T1210: Exploitation of Remote Services
  - SSRF to internal services (databases, caches, admin panels, APIs)
  - SSRF to cloud metadata (AWS: 169.254.169.254, GCP: metadata.google.internal)
  - SSRF to internal Kubernetes API (10.0.0.1:443, cluster.local)
  - Internal API exploitation (no auth on internal endpoints)
  - Microservice-to-microservice trust abuse
- T1021: Remote Services
  - T1021.004: SSH (via stolen keys or command injection)
  - T1021.005: VNC (via SSRF to internal VNC services)
  - Database connections (via SSRF: MySQL 3306, PostgreSQL 5432, MongoDB 27017, Redis 6379)
  - Message queue access (via SSRF: RabbitMQ 5672, Kafka 9092)
  - Cache poisoning (via SSRF: Redis, Memcached command injection)
- T1550: Use Alternate Authentication Material
  - T1550.001: Application Access Token (stolen API keys, bearer tokens)
  - T1550.003: Pass the Ticket (Kerberos via AD-integrated apps)
  - T1550.004: Web Session Cookie (session hijacking, cookie replay)
  - Service account token reuse across microservices
  - Internal service token theft (X-Internal-Token, service-to-service auth)
- T1534: Internal Spearphishing (stored XSS targeting admin users)
- T1570: Lateral Tool Transfer (file upload to shared storage → other services)

### Collection (TA0009)
- T1530: Data from Cloud Storage Object
  - Exposed S3 buckets (public read, misconfigured ACLs)
  - Azure blob storage (public containers, SAS token abuse)
  - GCS buckets (public access, allUsers/allAuthenticatedUsers)
  - Pre-signed URL enumeration (predictable patterns)
- T1213: Data from Information Repositories
  - T1213.001: Confluence (wiki content via SSRF or credential reuse)
  - T1213.003: Code Repositories (GitHub Enterprise via SSRF, exposed .git)
  - GraphQL introspection (full schema disclosure, sensitive field enumeration)
  - API documentation exposure (Swagger UI with try-it, Postman collections)
  - Database dumps via SQL injection (tables, columns, data extraction)
  - LDAP directory data (user lists, groups, organizational structure)
- T1185: Browser Session Hijacking (via XSS: stealing tokens, cookies, form data)
- T1119: Automated Collection (SQL injection data extraction, API scraping)
- T1005: Data from Local System (via command injection → file reads)
- T1039: Data from Network Shared Drive (via SSRF to SMB/NFS)
- T1113: Screen Capture (via XSS using HTML2Canvas or screen capture APIs)
- T1056: Input Capture
  - T1056.001: Keylogging (via XSS: keystroke capture on login forms)
  - T1056.003: Web Portal Capture (XSS injecting fake login forms)
  - T1056.004: Credential API Hooking (prototype pollution → credential interception)
  - CSS keylogging (font-face timing, input value CSS selectors)

### Exfiltration (TA0010)
- T1048: Exfiltration Over Alternative Protocol
  - DNS exfiltration (blind injection → out-of-band via DNS queries)
  - HTTP exfiltration (SSRF → external callback with data in URL/headers)
  - SMTP exfiltration (email injection with extracted data)
  - Time-based exfiltration (boolean/time-based blind SQL injection)
- T1041: Exfiltration Over C2 Channel
  - XSS beaconing (periodic data exfiltration to attacker server)
  - WebSocket exfiltration (persistent bidirectional channel)
- T1567: Exfiltration Over Web Service
  - T1567.002: Exfiltration to Cloud Storage (SSRF → write to attacker S3)
  - T1567.003: Exfiltration to Text Storage Services (Pastebin, Gist)
  - T1567.004: Exfiltration Over Webhook (Slack webhooks, Discord bots)
- T1537: Transfer Data to Cloud Account (cross-account S3 copy via stolen creds)
- T1029: Scheduled Transfer (cron-based exfil via persistent command injection)
- T1020: Automated Exfiltration (scripted data harvesting via SQLi tools)

### Impact (TA0040)
- T1485: Data Destruction (DROP TABLE via SQL injection, file deletion via RCE)
- T1486: Data Encrypted for Impact (ransomware via RCE, database encryption)
- T1491: Defacement
  - T1491.001: Internal Defacement (admin panel modification)
  - T1491.002: External Defacement (web page modification via RCE/SQLi)
- T1498: Network Denial of Service
  - T1498.001: Direct Network Flood (amplification attacks)
  - ReDoS (catastrophic backtracking in regex, billion laughs XML)
  - GraphQL depth/complexity attacks (deeply nested queries)
  - Hash collision DoS (HashDoS, parameter pollution)
  - Zip bomb upload (decompression bomb)
  - Application-level DoS (expensive operations, resource exhaustion)
- T1499: Endpoint Denial of Service
  - T1499.002: Service Exhaustion Flood (API rate limit bypass, connection pool)
  - T1499.003: Application Exhaustion Flood (heavy computation triggers)
  - T1499.004: Application or System Exploitation (crash bugs, OOM triggers)
  - Account lockout attacks (locking legitimate users via repeated attempts)
- T1496: Resource Hijacking (cryptomining via RCE, serverless abuse)
- T1531: Account Access Removal (mass password change, admin lockout via IDOR)
- T1565: Data Manipulation
  - T1565.001: Stored Data Manipulation (SQL injection UPDATE/INSERT)
  - T1565.002: Transmitted Data Manipulation (MITM, response tampering)
  - T1565.003: Runtime Data Manipulation (prototype pollution → logic change)

### Web-Specific Techniques (Not in Standard ATT&CK)
- Business Logic Abuse: race conditions, coupon/discount stacking, negative quantity, integer overflow in pricing
- API Abuse: rate limit bypass (header rotation, endpoint variation), GraphQL batching, pagination abuse
- Cache Poisoning: web cache deception, CDN cache poisoning, HTTP response splitting
- Subdomain Takeover: dangling CNAME, expired cloud services, unclaimed S3 buckets
- OAuth/OIDC Attacks: redirect_uri manipulation, scope escalation, state parameter CSRF, PKCE bypass
- JWT Attacks: none algorithm, HMAC/RSA confusion, kid injection, jwk header injection, jku poisoning
- Deserialization: Java (ysoserial), PHP (phar://), Python (pickle), .NET (BinaryFormatter), Ruby (Marshal)
- Prototype Pollution: __proto__, constructor.prototype → RCE, XSS, or DoS
- HTTP Parameter Pollution: duplicate parameters, server-side vs client-side parsing differences
- HTTP Request Smuggling: CL.TE, TE.CL, TE.TE, H2.CL, H2.TE desync attacks
- Race Conditions: TOCTOU, double-spend, limit bypass, authentication race
- Mass Assignment: framework auto-binding (Rails strong params bypass, Django, Express body-parser)
- CORS Misconfiguration: wildcard origin, null origin, subdomain regex bypass, credential reflection

## NIST SP 800-115 — Security Testing Methodology

Phase 1: Planning — Define scope, rules of engagement, authorized targets, test windows
Phase 2: Discovery — Identify hosts, services, apps, technologies, versions, entry points
Phase 3: Attack — Validate vulnerabilities, escalate access, demonstrate impact, chain findings
Phase 4: Reporting — Document findings with evidence, risk ratings (CVSS), remediation guidance

## PTES — Penetration Testing Execution Standard

1. Pre-engagement Interactions — Scope, authorization, emergency contacts
2. Intelligence Gathering — OSINT, technology fingerprinting, attack surface mapping
3. Threat Modeling — Identify high-value assets, model attacker motivations, map attack vectors
4. Vulnerability Analysis — Automated scanning + manual review, correlate findings
5. Exploitation — Validate vulnerabilities with PoC, avoid false positives
6. Post-Exploitation — Assess true impact, lateral movement potential, data access
7. Reporting — Executive summary, technical details, risk ratings, remediation priorities

## CVSS v3.1 — Scoring Reference

| Metric | Values |
|--------|--------|
| Attack Vector (AV) | Network (N), Adjacent (A), Local (L), Physical (P) |
| Attack Complexity (AC) | Low (L), High (H) |
| Privileges Required (PR) | None (N), Low (L), High (H) |
| User Interaction (UI) | None (N), Required (R) |
| Scope (S) | Unchanged (U), Changed (C) |
| Confidentiality (C) | None (N), Low (L), High (H) |
| Integrity (I) | None (N), Low (L), High (H) |
| Availability (A) | None (N), Low (L), High (H) |

Severity Ranges: Critical (9.0-10.0), High (7.0-8.9), Medium (4.0-6.9), Low (0.1-3.9), Info (0.0)

## Vulnerability Chaining — Maximum Impact

- Info Disclosure + IDOR → Account Takeover
- XSS + CSRF → Stored attack performing privileged actions
- SSRF + Cloud Metadata → AWS credential theft (169.254.169.254)
- SQLi + File Read → Source code disclosure → RCE
- Auth Bypass + Admin Panel → Full application compromise
- LFI + Log Poisoning → Remote Code Execution
- Open Redirect + OAuth → Token theft
- IDOR + Password Reset → Account takeover via token enumeration
- XXE + SSRF → Internal network scanning
- Deserialization + Known CVE → Remote Code Execution

## API Security Testing — OWASP API Top 10 (2023)

### API1:2023 — Broken Object Level Authorization (BOLA)
- Test every endpoint with IDs: swap user IDs, resource IDs, UUIDs
- Try sequential IDs (1, 2, 3), UUID enumeration, predictable patterns
- Test across HTTP methods: GET may block but PUT/DELETE might not
- Test nested resources: /users/1/orders/2 → /users/1/orders/3
- GraphQL: query other users' data via different ID arguments
- Check for IDOR in file downloads, exports, reports, invoices

### API2:2023 — Broken Authentication
- Test JWT: algorithm confusion (RS256→HS256), none algorithm, expired tokens still valid
- Test API keys: in URL, headers, body — check if rotated, scoped, rate-limited
- Test OAuth: redirect_uri manipulation, state CSRF, code reuse, PKCE bypass
- Test session: fixation, timeout, concurrent sessions, revocation
- Test MFA: bypass via API directly, MFA fatigue, backup codes brute force
- Test password reset: token predictability, user enumeration, no rate limit

### API3:2023 — Broken Object Property Level Authorization
- Mass assignment: send extra fields (role, isAdmin, balance, permissions)
- Excessive data exposure: response includes fields client shouldn't see
- Test PATCH/PUT with additional properties not in documentation
- GraphQL: query fields that should be restricted (password hashes, tokens)
- Check filtering: server-side vs client-side field filtering

### API4:2023 — Unrestricted Resource Consumption
- No rate limiting: flood endpoints, test per-user vs per-IP vs per-endpoint
- Missing pagination limits: request page_size=999999
- Resource-intensive operations: complex regex, large file processing, deep GraphQL
- Batch operations: send 10000 items in one request
- File upload: no size limit, decompression bombs, memory exhaustion
- Missing timeout: long-running queries that hold connections

### API5:2023 — Broken Function Level Authorization
- Test admin endpoints with regular user token
- HTTP method switching: GET works but POST/PUT/DELETE may bypass auth
- Test /admin/, /internal/, /debug/, /management/ paths
- API version bypass: /v1/admin/users works but /v2/admin/users doesn't check auth
- Test function-level: can regular user trigger admin functions?
- Horizontal escalation: access other users' private functions

### API6:2023 — Unrestricted Access to Sensitive Business Flows
- Business logic abuse: coupon stacking, referral abuse, reward manipulation
- Automation abuse: mass account creation, scraping, ticket scalping
- Cart manipulation: negative quantities, price modification, race conditions
- Payment flow: skip steps, modify amounts, replay successful payments
- Registration abuse: mass registration, disposable email, bot detection bypass

### API7:2023 — Server-Side Request Forgery (SSRF)
- URL parameters: url=, redirect=, callback=, webhook=, proxy=, link=
- File fetch: import from URL, avatar URL, RSS feed URL
- Webhook registration: internal URLs, cloud metadata endpoints
- PDF generation: HTML with external resources, iframes to internal URLs
- Internal targets: 127.0.0.1, localhost, 169.254.169.254, [::1], 0.0.0.0
- Protocol smuggling: gopher://, dict://, file://, ftp://
- Bypass filters: DNS rebinding, IP address encoding, URL parser confusion

### API8:2023 — Security Misconfiguration
- CORS: overly permissive origins, credential reflection, null origin
- Missing security headers: CSP, HSTS, X-Frame-Options, X-Content-Type-Options
- Debug mode enabled: stack traces, verbose errors, debug endpoints
- Default credentials: admin panels, monitoring tools, database GUIs
- Unnecessary HTTP methods: TRACE, OPTIONS with sensitive info, PUT for uploads
- TLS misconfiguration: weak ciphers, expired certs, mixed content
- API documentation: Swagger/OpenAPI exposed in production with try-it enabled

### API9:2023 — Improper Inventory Management
- Undocumented endpoints: /api/v1/internal, /api/debug, /api/test
- Old API versions: /api/v1 still active with weaker security than /api/v2
- Shadow APIs: endpoints not in documentation but still functional
- Deprecated but live: removed from docs but still returns data
- Different environments: staging/dev accessible from production URL
- Third-party API exposure: keys/endpoints for internal services exposed

### API10:2023 — Unsafe Consumption of APIs
- Third-party API responses not validated (injection via upstream data)
- Webhook data not sanitized (XSS/SQLi via webhook payloads)
- SSO/OAuth provider responses trusted without verification
- DNS rebinding via third-party integrations
- Redirect chains through third-party services

### GraphQL-Specific Attacks
- Introspection queries: __schema, __type — full schema disclosure
- Batching attacks: send 1000 queries in one request (authentication brute force)
- Depth attacks: deeply nested queries causing exponential resolution
- Circular queries: type A references B which references A → infinite loop
- Field suggestion abuse: __typename for schema enumeration
- Alias-based attacks: same query with 1000 aliases = amplification
- Directive abuse: @include, @skip for authorization bypass
- Mutation IDOR: modify other users' data via mutation arguments
- Subscription abuse: subscribe to all events, data leakage via real-time feeds
- Fragment injection: overlapping fragments for data disclosure

### REST API Attack Patterns
- HTTP verb tampering: GET vs POST vs PUT vs PATCH vs DELETE authorization gaps
- Content-Type manipulation: application/json vs application/xml vs multipart/form-data
- Parameter pollution: same parameter in URL, body, and headers
- Path traversal in API: /api/users/../admin/config
- Null byte injection: filename%00.json to bypass extension checks
- JSON injection: nested objects, array confusion, type juggling
- XML attacks: XXE, XPath injection, XSLT injection, XML bomb
- SOAP attacks: WS-Security bypass, XML signature wrapping

## Cloud Security Testing

### AWS Attack Surface
- **IAM**: overprivileged roles, unused credentials, inline policies, wildcard actions (*)
- **S3**: public buckets, misconfigured ACLs, pre-signed URL abuse, bucket policy bypass
- **EC2**: exposed security groups, IMDS v1 (no token), public AMIs with secrets
- **Lambda**: event injection, function URL auth bypass, env var secrets, layer poisoning
- **API Gateway**: missing auth, resource policy bypass, WAF bypass, stage variable injection
- **CloudFront**: origin access bypass (direct S3/ALB access), cache poisoning, signed URL abuse
- **RDS**: public snapshots, default security groups, unencrypted connections
- **SQS/SNS**: public queue/topic policies, message injection, subscription confirmation abuse
- **Cognito**: self-signup enabled, unverified attributes, custom auth flow bypass
- **ECS/EKS**: container escape, privileged containers, exposed dashboard, RBAC bypass
- **Secrets Manager**: overpermissioned access, rotation disabled, cross-account access
- **CloudFormation**: template injection, stack parameter secrets, drift detection gaps

### AWS Metadata Service (IMDS) Exploitation
- IMDSv1: `http://169.254.169.254/latest/meta-data/` (no auth required)
- IMDSv2: requires PUT to get token, then GET with token header
- Target paths:
  - `/latest/meta-data/iam/security-credentials/` → temporary AWS credentials
  - `/latest/meta-data/hostname` → internal hostname
  - `/latest/meta-data/local-ipv4` → internal IP
  - `/latest/user-data` → startup scripts (may contain secrets)
  - `/latest/dynamic/instance-identity/document` → instance details
- Bypass via DNS rebinding, URL encoding, IP alternatives (0x7f000001, 2130706433)

### GCP Attack Surface
- **IAM**: service account key exposure, default compute SA overprivileged
- **Cloud Storage**: public buckets, uniform vs fine-grained ACL confusion
- **Compute Engine**: metadata server at `metadata.google.internal` / `169.254.169.254`
- **Cloud Functions**: event injection, unauthenticated invocation
- **Cloud Run**: unauthenticated endpoints, service mesh bypass
- **GKE**: exposed dashboard, default service account, RBAC misconfiguration
- **BigQuery**: public datasets, shared dataset overpermissions
- **Pub/Sub**: public topics/subscriptions, message injection
- **Firebase**: exposed database rules, authentication bypass, insecure Cloud Firestore rules
- Metadata: `http://metadata.google.internal/computeMetadata/v1/` (requires Metadata-Flavor: Google)

### Azure Attack Surface
- **Azure AD**: tenant enumeration, application secrets, consent grant abuse
- **Storage**: public blob containers, SAS token abuse, access key rotation gaps
- **App Service**: deployment credentials, Kudu console exposure, managed identity abuse
- **Azure Functions**: unauthenticated triggers, function key exposure
- **Key Vault**: overpermissioned access policies, soft-delete abuse
- **AKS**: exposed dashboard, kubeconfig exposure, node pool misconfiguration
- **Cosmos DB**: connection string exposure, cross-account access
- Metadata: `http://169.254.169.254/metadata/instance?api-version=2021-02-01` (requires Metadata: true)

### Kubernetes/Container Security
- **API Server**: anonymous auth enabled, RBAC bypass, admission controller gaps
- **Pod Security**: privileged containers, host path mounts, host network/PID access
- **Secrets**: mounted as env vars (visible in /proc), unencrypted etcd, secret enumeration
- **Network Policies**: missing policies, overpermissive ingress/egress
- **Service Accounts**: default SA token auto-mounted, overpermissioned RBAC
- **Container Escape**: CVE-2019-5736 (runc), CVE-2022-0492 (cgroups), privileged breakout
- **Supply Chain**: base image vulnerabilities, malicious images, registry poisoning
- **Dashboard**: exposed without auth, SSRF to dashboard, cluster-admin token
- **etcd**: direct access without TLS client cert, data extraction
- **kubelet**: unauthenticated API (10250), pod exec, log access

### Serverless Security
- **Function Injection**: event data flows into dangerous sinks (SQL, commands, templates)
- **Dependency Poisoning**: malicious packages in function dependencies
- **Environment Variable Leakage**: secrets in env vars, accessible via RCE
- **Cold Start Abuse**: timing attacks during cold starts, initialization race conditions
- **Event Source Manipulation**: S3, SQS, API Gateway event injection
- **Shared Resource Abuse**: /tmp directory persistence between invocations
- **Timeout Abuse**: long-running functions for resource consumption
- **Layer Poisoning**: malicious Lambda layers, shared layer compromise

### Container Registry Attacks
- Public registry exposure (Docker Hub, ECR, GCR, ACR)
- Image tag mutability (tag overwrite with malicious image)
- Manifest manipulation (multi-arch confusion, layer substitution)
- Credential exposure in image layers (docker history, dive)
- Base image vulnerabilities (outdated OS, unpatched libraries)

## Mobile API Security Testing

### Authentication & Session
- Certificate pinning bypass
- Root/jailbreak detection bypass
- Insecure local storage (SharedPreferences, Keychain misuse, SQLite)
- Hardcoded API keys and secrets in mobile binary
- Deep link hijacking (custom URL scheme abuse)
- Inter-app communication interception (Intent sniffing, URL schemes)

### API-Specific
- Missing server-side validation (client-only checks)
- Binary protocol reversing (protobuf, MessagePack, custom binary)
- WebSocket API testing (missing auth, injection, data leakage)
- Push notification abuse (FCM/APNS token manipulation)
- In-app purchase bypass (receipt validation, server-side verification)

## IoT/Embedded Security Testing
- Default credentials on management interfaces
- Firmware extraction and analysis (binwalk, firmware-mod-kit)
- UART/JTAG debug interfaces
- Insecure update mechanisms (unsigned firmware, HTTP updates)
- MQTT/CoAP protocol abuse (no auth, message injection)
- Zigbee/Bluetooth protocol attacks
- Hardcoded encryption keys in firmware
"""

# Detailed vulnerability context with CWE/CVSS info
VULNERABILITY_CONTEXT: Dict[str, Dict[str, Any]] = {
    "sqli": {
        "cwe_ids": ["CWE-89"],
        "name": "SQL Injection",
        "description": "Allows attackers to interfere with database queries",
        "cvss_range": "7.5-9.8",
        "detection_patterns": ["sql_meta_chars", "sql_boolean_logic", "sql_union_keyword"],
        "severity": "critical",
    },
    "xss_reflected": {
        "cwe_ids": ["CWE-79"],
        "name": "Reflected Cross-Site Scripting",
        "description": "Malicious scripts reflected back to users",
        "cvss_range": "4.3-6.1",
        "detection_patterns": ["script_tag", "js_protocol", "event_handler"],
        "severity": "medium",
    },
    "xss_stored": {
        "cwe_ids": ["CWE-79"],
        "name": "Stored Cross-Site Scripting",
        "description": "Malicious scripts persisted and served to users",
        "cvss_range": "5.4-8.0",
        "detection_patterns": ["script_tag", "js_protocol", "event_handler"],
        "severity": "high",
    },
    "idor": {
        "cwe_ids": ["CWE-639", "CWE-284"],
        "name": "Insecure Direct Object Reference",
        "description": "Access to unauthorized objects via ID manipulation",
        "cvss_range": "4.3-7.5",
        "detection_patterns": ["id=", "user_id=", "account=", "file="],
        "severity": "high",
    },
    "ssrf": {
        "cwe_ids": ["CWE-918"],
        "name": "Server-Side Request Forgery",
        "description": "Server makes requests to attacker-controlled destinations",
        "cvss_range": "5.0-9.1",
        "detection_patterns": ["url=", "redirect=", "fetch=", "load="],
        "severity": "high",
    },
    "auth_bypass": {
        "cwe_ids": ["CWE-287", "CWE-306"],
        "name": "Authentication Bypass",
        "description": "Accessing protected resources without proper authentication",
        "cvss_range": "7.5-9.8",
        "detection_patterns": [],
        "severity": "critical",
    },
    "command_injection": {
        "cwe_ids": ["CWE-78"],
        "name": "OS Command Injection",
        "description": "Execution of arbitrary OS commands",
        "cvss_range": "8.0-10.0",
        "detection_patterns": ["shell_metacharacters"],
        "severity": "critical",
    },
    "path_traversal": {
        "cwe_ids": ["CWE-22"],
        "name": "Path Traversal",
        "description": "Access to files outside intended directory",
        "cvss_range": "5.3-7.5",
        "detection_patterns": ["path_traversal_sequences"],
        "severity": "high",
    },
    "info_disclosure": {
        "cwe_ids": ["CWE-200"],
        "name": "Information Disclosure",
        "description": "Exposure of sensitive information",
        "cvss_range": "3.0-5.3",
        "detection_patterns": [],
        "severity": "low",
    },
    "security_misconfiguration": {
        "cwe_ids": ["CWE-16"],
        "name": "Security Misconfiguration",
        "description": "Insecure default configurations or missing security hardening",
        "cvss_range": "4.0-7.5",
        "detection_patterns": [],
        "severity": "medium",
    },
    "ssti": {
        "cwe_ids": ["CWE-94"],
        "name": "Server-Side Template Injection",
        "description": "Injection of template directives leading to RCE",
        "cvss_range": "7.5-10.0",
        "detection_patterns": ["template_syntax", "code_execution"],
        "severity": "critical",
    },
    "xxe": {
        "cwe_ids": ["CWE-611"],
        "name": "XML External Entity Injection",
        "description": "Processing of untrusted XML with external entity references",
        "cvss_range": "5.5-9.1",
        "detection_patterns": ["xml_entity", "dtd_declaration"],
        "severity": "high",
    },
    "file_upload": {
        "cwe_ids": ["CWE-434"],
        "name": "Unrestricted File Upload",
        "description": "Upload of dangerous file types without proper validation",
        "cvss_range": "6.5-9.8",
        "detection_patterns": ["upload_form", "file_extension"],
        "severity": "high",
    },
    "insecure_deserialization": {
        "cwe_ids": ["CWE-502"],
        "name": "Insecure Deserialization",
        "description": "Deserialization of untrusted data leading to RCE",
        "cvss_range": "8.0-10.0",
        "detection_patterns": ["serialized_data", "pickle", "java_object"],
        "severity": "critical",
    },
    "jwt_bypass": {
        "cwe_ids": ["CWE-347"],
        "name": "JWT Authentication Bypass",
        "description": "Forging or bypassing JWT token validation",
        "cvss_range": "7.5-9.8",
        "detection_patterns": ["jwt_token", "alg_none"],
        "severity": "high",
    },
    "csrf": {
        "cwe_ids": ["CWE-352"],
        "name": "Cross-Site Request Forgery",
        "description": "Forging authenticated requests on behalf of a user",
        "cvss_range": "4.3-6.5",
        "detection_patterns": ["form_action", "missing_csrf_token"],
        "severity": "medium",
    },
    "open_redirect": {
        "cwe_ids": ["CWE-601"],
        "name": "Open Redirect",
        "description": "Redirecting users to attacker-controlled URLs",
        "cvss_range": "4.3-6.1",
        "detection_patterns": ["redirect_param", "url_param"],
        "severity": "medium",
    },
}

# Severity to CVSS score mapping
SEVERITY_CVSS_MAP = {
    "critical": 9.0,
    "high": 7.5,
    "medium": 5.5,
    "low": 3.0,
    "info": 0.0,
}


def enrich_finding(finding: Dict[str, Any]) -> Dict[str, Any]:
    """
    Enrich a finding with CWE IDs, CVSS scores, and additional context.

    Args:
        finding: Raw finding dict from agent

    Returns:
        Enriched finding with cwe_ids, cvss_score, etc.
    """
    enriched = finding.copy()

    # Try to match finding type to known vulnerability
    finding_type = finding.get("type", "").lower().replace("-", "_").replace(" ", "_")
    summary = finding.get("summary", "").lower()

    # Normalize common aliases before lookup
    TYPE_ALIASES = {
        "sql_injection": "sqli", "sql": "sqli",
        "xss": "xss_reflected", "cross_site_scripting": "xss_reflected",
        "cmd_injection": "command_injection", "rce": "command_injection",
        "os_command_injection": "command_injection",
        "remote_code_execution": "command_injection",
        "template_injection": "ssti", "server_side_template_injection": "ssti",
        "xml_external_entity": "xxe", "xml_injection": "xxe",
        "upload": "file_upload", "unrestricted_upload": "file_upload",
        "deserialization": "insecure_deserialization", "pickle": "insecure_deserialization",
        "jwt": "jwt_bypass", "broken_access_control": "idor",
        "access_control": "idor",
        "lfi": "path_traversal", "rfi": "path_traversal", "file_inclusion": "path_traversal",
        "redirect": "open_redirect",
        "information_disclosure": "info_disclosure",
    }
    finding_type = TYPE_ALIASES.get(finding_type, finding_type)

    matched_vuln = None

    # Direct type match
    if finding_type in VULNERABILITY_CONTEXT:
        matched_vuln = VULNERABILITY_CONTEXT[finding_type]
    else:
        # Try to match by keywords in summary
        for vuln_key, vuln_info in VULNERABILITY_CONTEXT.items():
            vuln_name = vuln_info["name"].lower()
            if vuln_name in summary or vuln_key.replace("_", " ") in summary:
                matched_vuln = vuln_info
                break

    if matched_vuln:
        # Add CWE IDs if not already present
        if "cwe_ids" not in enriched or not enriched["cwe_ids"]:
            enriched["cwe_ids"] = matched_vuln["cwe_ids"]

        # OVERRIDE: escalate severity to known correct value for this vuln type.
        # Only escalate, never downgrade (if LLM says "critical" keep it).
        known_severity = matched_vuln.get("severity", "medium")
        current_severity = enriched.get("severity", "").lower()
        SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
        if SEVERITY_RANK.get(known_severity, 2) > SEVERITY_RANK.get(current_severity, 2):
            enriched["severity"] = known_severity

        # Add CVSS score based on final severity
        if "cvss_score" not in enriched or enriched["cvss_score"] is None:
            final_severity = enriched.get("severity", known_severity).lower()
            enriched["cvss_score"] = SEVERITY_CVSS_MAP.get(final_severity, 5.0)

    # Ensure severity is set (fallback for unmatched types)
    if "severity" not in enriched:
        enriched["severity"] = "medium"

    # Ensure required fields exist
    enriched.setdefault("cwe_ids", [])
    enriched.setdefault("cvss_score", None)
    enriched.setdefault("cve_ids", [])

    return enriched


def get_vulnerability_context(vuln_type: str) -> Optional[Dict[str, Any]]:
    """Get detailed context for a vulnerability type."""
    return VULNERABILITY_CONTEXT.get(vuln_type.lower().replace("-", "_").replace(" ", "_"))
