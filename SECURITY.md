# Security & Air-Gapped Evaluation Policy

## Zero-Trust Offline Execution Guarantee

All sSAM black-box evaluation artifacts are engineered for **strict air-gapped execution**:

- **Zero Telemetry & Zero Network Calls**: Neither the compiled extensions nor the plaintext evaluation harness initiates any network request, license phone-home, or telemetry upload.
- **Read-Only, Unprivileged Container Compatibility**: The offline CPU verification image runs as non-root `UID 1000` with `0` SUID/SGID binaries, root-owned read-only evaluation scripts (`0555`/`0444`), and passes full verification under:
  `--network=none --read-only --tmpfs /tmp:rw,noexec,nosuid --cap-drop=ALL --security-opt=no-new-privileges:true`.
- **Plaintext Auditable Harness**: Every benchmark and verification script in the evaluation harness is delivered in readable Python so security teams can audit every I/O operation before running against local model weights.

## Pre-Release Five-Gate Audit

Every release wheel and offline evaluation archive must pass five automated security gates with **0 violations**:

1. **Gate 1 (Wheel Inventory)**: Strict 2-binary compiled layout (2 stripped native extensions), minimal package entry point and `.pyi` type stub, zero source residue.
2. **Gate 2 (ELF Section Scan)**: `readelf -S` confirms `0` `.debug_*` sections and `0` `.comment` sections across all `.so` binaries.
3. **Gate 3 (Dynamic Symbol Export Whitelist)**: `nm -D --defined-only` confirms strict module entry-point-only exports with zero internal symbol leakage.
4. **Gate 4 (Static & Runtime Reflection Audit)**: Zero leaked internal identifiers, numeric constants, or build host paths across `strings -a` and live Python introspection.
5. **Gate 5 (Container Forensics)**: `docker history` hygiene, `UID 1000`, `0` SUID/SGID binaries, `100%` `dist-info/RECORD` SHA256 integrity, `100%` pure UTC (`Z`) OCI config and layer history timestamps, and full 7/7 offline suite pass.

## Reporting Security or Verification Findings

If you discover any security concern, integrity mismatch, or unexpected behavior during independent evaluation, please contact **[mtj5576@gmail.com](mailto:mtj5576@gmail.com)**.
