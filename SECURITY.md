# Security Policy

## Supported Versions

Only the latest release is supported with security fixes.

## Deployment

- **Frigate access:** winnow sends no login to Frigate, so it needs Frigate's unauthenticated port 5000. Anyone who can reach that port controls Frigate. Keep it on a trusted network, such as a Docker network shared with winnow, and never expose it to the internet.
- **Immich API key:** give the key only the permissions listed for `API_KEY` in the [README](README.md#connection). Leave out `person.merge` unless you use `MERGE_DUPLICATE_PEOPLE`; merges cannot be undone. Keep the key in `.env` or a secret store, not in a committed file.
- **Connections:** over `http://`, the API key and photos travel unencrypted. Use `https://` unless the network is trusted.
- **Private files:** the output folder holds face crops, and the data folder holds names and photo IDs. Restrict both to UID 568 and your own account.
- **Container:** winnow runs as UID/GID 568, not root, and needs no published ports. The optional `WINNOW_HTTP_PORT` pages are read-only but have no login; keep that port on a trusted network.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities.

Email **holden@arch.fyi** with:

- A description of the vulnerability and its potential impact
- Steps to reproduce or a proof of concept
- Any suggested fix, if you have one

You will receive an acknowledgement within 48 hours. If the vulnerability is confirmed, a fix will be released as soon as possible and you will be credited in the changelog unless you prefer otherwise.
