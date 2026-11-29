# dsh-ds41f-mlx 0.1.0-p5 — distributable bundle

- Package: `dsh-ds41f-mlx-0.1.0-p5.tgz` (npm tarball, local install)
- Runtime endpoint for the Windows DSH on this LAN: **http://192.168.68.55:8000**
- Model: `deepseek-v4.1-flash`
- Download server on this LAN: **http://192.168.68.55:8081/**
- Install guide: [INSTALL.md](INSTALL.md) / [INSTALL.ja.md](INSTALL.ja.md)
- Profile override: [profile-override.patch.yml](profile-override.patch.yml)
- Tarball-install verification: [install-verification.json](install-verification.json) (19 checks, 0 failures)
- Profile-override verification: [profile-override-verification.txt](profile-override-verification.txt)
- Checksums: [SHA256SUMS](SHA256SUMS)

Windows quick start (download from the LAN server, then install):

```powershell
Invoke-WebRequest http://192.168.68.55:8081/dsh-ds41f-mlx-0.1.0-p5.tgz -OutFile $env:USERPROFILE\Downloads\dsh-ds41f-mlx-0.1.0-p5.tgz
dsh plugin --profile <profile> add $env:USERPROFILE\Downloads\dsh-ds41f-mlx-0.1.0-p5.tgz
```

The profile override was verified with `dsh --dump-config`: the patched row shows
`baseURL: http://192.168.68.55:8000` ([verification](profile-override-verification.txt)).

Then merge `profile-override.patch.yml` into
`%USERPROFILE%\.dsh\profiles\<profile>\cordis.patch.yml` and restart DSH.
The Runtime is plaintext and unauthenticated; keep it on the trusted LAN.
