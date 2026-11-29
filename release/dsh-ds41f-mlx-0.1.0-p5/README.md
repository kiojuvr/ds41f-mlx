# dsh-ds41f-mlx 0.1.0-p5 — distributable bundle

- Package: `dsh-ds41f-mlx-0.1.0-p5.tgz` (npm tarball, local install)
- Runtime endpoint for the Windows DSH on this LAN: **http://192.168.68.55:8000**
- Model: `deepseek-v4.1-flash`
- Install guide: [INSTALL.md](INSTALL.md) / [INSTALL.ja.md](INSTALL.ja.md)
- Profile override: [profile-override.patch.yml](profile-override.patch.yml)
- Tarball-install verification: [install-verification.json](install-verification.json) (19 checks, 0 failures)
- Checksums: [SHA256SUMS](SHA256SUMS)

Windows quick start (from this directory or a copied tarball):

```powershell
dsh plugin --profile <profile> add C:\path\dsh-ds41f-mlx-0.1.0-p5.tgz
```

Then merge `profile-override.patch.yml` into
`%USERPROFILE%\.dsh\profiles\<profile>\cordis.patch.yml` and restart DSH.
The Runtime is plaintext and unauthenticated; keep it on the trusted LAN.
