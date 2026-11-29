# 別マシンへの `dsh-ds41f-mlx` インストール

これは Runtime ではなく Harness プラグインです。使用するプロファイルへ
インストールし、Runtime の LAN URL を設定してください。

## 前提

- 対応する DeepSeek Harness（`engines.dsh` は `>=0.2.2-rc.3 <0.3.0`）。
- DSH ホストから Runtime のポート（既定 8000）へ到達できること。
- `dsh-ds41f-mlx-0.1.0-p5.tgz`。

## ダウンロード

この LAN では **http://192.168.68.55:8081/** で配布しています。PowerShell:

```powershell
Invoke-WebRequest http://192.168.68.55:8081/dsh-ds41f-mlx-0.1.0-p5.tgz -OutFile $env:USERPROFILE\Downloads\dsh-ds41f-mlx-0.1.0-p5.tgz
```

## インストール

Windows PowerShell の例:

```powershell
dsh plugin --profile <profile> add C:\Users\<you>\Downloads\dsh-ds41f-mlx-0.1.0-p5.tgz
```

インストール後に DSH を再起動します。

## Runtime の指定

既定は `http://127.0.0.1:8000`（同一マシン専用）です。別マシンの Runtime には
次のプロファイル上書きを使ってください。

```text
%USERPROFILE%\.dsh\profiles\<profile>\cordis.patch.yml
```

```yaml
- id: ds41f-mlx
  config:
    runtime:
      baseURL: http://192.168.68.55:8000
```

`id` は bundle が挿入した行への設定上書きです。再起動後、モデル選択で
**`ds41f-mlx (local)`** を選びます。

## 確認

```powershell
Invoke-RestMethod http://192.168.68.55:8000/health
Invoke-RestMethod http://192.168.68.55:8000/v1/models
```

`/health` が `status: ready` / `model_ready: true` なら接続できます。DSH で
`/ds41f-mlx` を実行すると readiness、モデル、コンテキスト、patch 予算、
起動以降のログ件数、直近の拒否を確認できます。

Runtime は認証を持たないため、信頼できる LAN 内だけで使用し、インターネットへ
公開しないでください。macOS 側で TCP 8000 の受信が許可されている必要があります。

## 制限

- プラグインによる自動画像 offload はありません。同梱 adapter の画像数・
  バイト上限の既存経路は残ります。
- R1 の request ID 相関は HTTP non-2xx のみです。HTTP 200 後の SSE 拒否には
  client 側の status / request ID がありません。
- A5(e) は tool 追加と system prompt 変更を同時に行う機能 E2E で、送信 wire の
  ブロック種別・順序までは保証しません。
- Plugin Manager の実描画はビルド環境では未確認です。
