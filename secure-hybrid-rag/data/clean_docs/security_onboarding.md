# Security Onboarding & Access Control Guide

**Document ID:** `SEC-ONB-2026`  
**Classification:** Internal — Mandatory for All Personnel  

## Zero-Trust Security Mindset

Every engineer and operator is responsible for protecting customer data, model weights, and internal APIs. We operate on a least-privilege, zero-trust model: network location never grants implicit trust, all service-to-service traffic is mutually authenticated, and production access is always time-bound and auditable.

## Day-1 Mandatory Checklist

1. **Hardware MFA Enrollment (`SEC-MFA-01`):** Register two FIDO2 hardware security keys (e.g., YubiKey 5C) within **24 hours** of account activation. SMS-based OTP is disabled across all corporate IdP profiles.
2. **SSH & Git Signing (`SEC-GIT-02`):** Configure ED25519 SSH keys (`ssh-ed25519`) and enable signed commits (`git config commit.gpgsign true`) before pushing to any repository.
3. **ZTNA Client Setup (`corp-ztna-v3`):** Install the endpoint agent and verify device posture checks pass on port `443/TCP` and WireGuard UDP port `51820`.

## Credential Hygiene & Rotation

- **API Keys & Service Tokens:** Personal access tokens expire automatically after **90 days**; production service accounts rotate every **30 days** via Vault (`vault-prod-us1`).
- **Secrets Scanning:** Never commit `.env` files, database credentials, or bearer tokens (`sk-...`, `AIza...`). Pre-commit hooks block pushes matching high-entropy patterns.

## Incident Reporting (`SEC-SEV1`)

If you suspect credential exposure, prompt injection tampering in production corpora, or unauthorized data access, immediately page the on-call security team via `/incident sec-sev1` in Slack or email `soc@acme-cloud.example` within **15 minutes** of discovery. Do not attempt to delete audit logs or remediate silently.
