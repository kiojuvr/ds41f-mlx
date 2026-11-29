# 別マシンへの `dsh-ds41f-mlx` インストール

GitHub で共有するリポジトリからインストールします。これは Runtime ではなく
Harness プラグインです。Runtime は LAN 上で到達可能である必要があります。

## 前提

- 対応する DeepSeek Harness（`engines.dsh` は `>=0.2.2-rc.3 <0.3.0`）。
- DSH ホストに Git。
- DSH ホストから Runtime のポート（既定 8000）へ到達できること。

## GitHub からインストール

Windows PowerShell の例（profile と clone path は読み替え）:

```powershell
git clone https://github.com/kiojuvr/ds41f-mlx.git $env:USERPROFILE\src\ds41f-mlx
dsh plugin --profile <profile> add `
  $env:USERPROFILE\src\ds41f-mlx\plugins\dsh-ds41f-mlx
```

インストール後、DSH を再起動します。更新は clone を pull して再起動:

```powershell
git -C $env:USERPROFILE\src\ds41f-mlx pull
```

## Runtime の指定

接続先は、公式 DeepSeek 接続（`llm-deepseek`）に設定した `baseURL` を既定として
使います。DSH の設定画面でその接続先を Runtime に向けていれば、このプラグイン
側の設定は不要です。継承した接続先が ds41f-mlx Runtime として応答しない場合
（公開 API のままなど）、ルートは登録されず、起動ログに理由が 1 回だけ出ます。

別の接続先を使いたい場合は、次のプロファイル上書きで明示します。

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
公開しないでください。

## 制限

- プラグインによる自動画像 offload はありません。同梱 adapter の画像数・
  バイト上限の既存経路は残ります。
- R1 の request ID 相関は HTTP non-2xx のみです。HTTP 200 後の SSE 拒否には
  client 側の status / request ID がありません。
- A5(e) は tool 追加と system prompt 変更を同時に行う機能 E2E で、送信 wire の
  ブロック種別・順序までは保証しません。
- Plugin Manager の実描画はビルド環境では未確認です。
