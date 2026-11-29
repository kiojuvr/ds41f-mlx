# `dsh-ds41f-mlx` のインストール

新規ユーザーがゼロから動く状態にするまでの手順です。所要時間は約 5 分。
ds41f-mlx Runtime はすでに別マシンで稼働している前提です。

[English](INSTALL.md) | 日本語

## はじめる前に

用意するもの:

| 項目 | 確認方法 |
| --- | --- |
| 稼働中の ds41f-mlx Runtime | `Invoke-RestMethod http://<runtime-host>:8000/health` が `status: ready` と `model_ready: true` を返す。 |
| DeepSeek Harness `>=0.2.2-rc.3 <0.3.0` | `dsh --version` |
| Harness ホスト上の Git | `git --version` |
| ネットワーク到達性 | Harness ホストから Runtime ホストの TCP 8000 へ接続できる。 |

このパッケージは Harness の**プラグイン**であり、Runtime ではありません。
モデルを読み込むことも、DeepSeek の API キーを使うこともありません。

以下、`<profile>` は設定を変更する DSH プロファイル名に読み替えてください。
既存の環境を触りたくない場合は、専用プロファイルを作ってそこに入れるのが安全です。

## 手順 1 — Runtime を確認する

Harness ホストから実行します。

```powershell
Invoke-RestMethod http://192.168.68.55:8000/health
Invoke-RestMethod http://192.168.68.55:8000/v1/models
```

`status: ready`、`model_ready: true`、そして `deepseek-v4.1-flash` などの
モデル情報が返れば OK です。ここで失敗する場合は、まず Runtime かネットワークを
直してください。プラグインはこの状態を前提にしています。

## 手順 2 — プラグインを入れる

```powershell
git clone https://github.com/kiojuvr/ds41f-mlx.git $env:USERPROFILE\src\ds41f-mlx
dsh plugin --profile <profile> add `
  $env:USERPROFILE\src\ds41f-mlx\plugins\dsh-ds41f-mlx
```

初回実行時にプロファイルが作成され、ローカルパッケージが bundle 一覧に
追加されます。**clone した場所は動かさないでください**。プロファイルはこの
パスを参照するため、移動・削除するとプラグインが壊れます。

macOS / Linux でもパスを読み替えれば同じです。

```sh
git clone https://github.com/kiojuvr/ds41f-mlx.git ~/src/ds41f-mlx
dsh plugin --profile <profile> add ~/src/ds41f-mlx/plugins/dsh-ds41f-mlx
```

## 手順 3 — 接続先を Runtime に向ける

このプラグインは**公式 DeepSeek 接続のエンドポイントを再利用**するので、
通常ここでの設定は不要です。

DSH で **設定 → モデル → `DeepSeek (deepseek-official)` を編集 →
カスタマイズされた設定 → ベースURL** を開き、Runtime の URL
（例: `http://192.168.68.55:8000`）を入力してください。

> **この操作は公式 `deepseek-official` ルートの接続先も Runtime に変えます。**
> 公式ルートは公開 API のままにしておきたい場合は、ここは変更せず、次の
> 「このルートだけ別の接続先にする」を使ってください。

プロファイルを直接編集する場合、値の実体は名前が
`@deepseek-ai/dsh-llm-deepseek-api-key` の行（通常 id は `llm-deepseek`）です。

```text
%USERPROFILE%\.dsh\profiles\<profile>\cordis.patch.yml
```

```yaml
- id: llm-deepseek
  config:
    baseURL: http://192.168.68.55:8000
```

### このルートだけ別の接続先にする

公式接続は公開 API のままにしておき、このルートだけ Runtime を向けたい場合は、
プラグイン自身の行に接続先を書きます。

```yaml
- id: ds41f-mlx
  config:
    runtime:
      baseURL: http://192.168.68.55:8000
```

`id` は bundle が挿入した行への上書きなので、パッケージ側の設定は変更されません。
使い捨てのプロファイルなら起動時に同じファイルを渡すこともできます。

```powershell
dsh --profile <profile> --patch C:\path\ds41f-mlx-remote.patch.yml
```

`runtime.baseURL` を明示した場合は公式接続より優先され、起動時の Runtime 確認も
スキップされます。

## 手順 4 — 再起動してルートを選ぶ

DSH を**完全に再起動**します（プラグインの追加はページ再読み込みでは反映されません）。
モデル選択を開き、次のものを選びます。

- プロバイダーグループ **`ds41f-mlx (local)`**
- モデル **`DeepSeek-V4.1-Flash (ds41f-mlx)`**（`local` / `ローカル` バッジ付き）

モデル名は Runtime が広告した id に従います。リファレンス構成では
`deepseek-v4.1-flash` です。

## 手順 5 — 動作確認

`Reply with OK.` のような短いメッセージを送ります。正常なら数秒で応答が返ります。

続いて `/ds41f-mlx` を実行します。

```text
ds41f-mlx local route
  endpoint: http://192.168.68.55:8000
  endpoint source: official DeepSeek connection "llm-deepseek"
  readiness: ready (probe 1m ago)
  model: deepseek-v4.1-flash
  context: 1,048,576 tokens
  fresh Vision patch budget: 36,864
  attempt log: C:\Users\<you>\.dsh\logs\ds41f-mlx
  observations (since activation): 2 calls, 0 failures, 0 refusal-suspect, 5 probes
  last call: ok at 2026-11-29T07:45:11.125Z (turn 1, step 1, model deepseek-v4.1-flash)
  last estimate: n/a
  last refusal: none (since activation; this is not a check of the retained log)
  patch estimator: off (no estimate recorded); never requests offload
```

主な行の意味:

| 行 | 意味 |
| --- | --- |
| `endpoint` | このルートが使っている Runtime の URL。 |
| `endpoint source` | 接続先を公式接続から引き継いだ場合だけ表示。引き継ぎ元の接続名。 |
| `readiness` | 直近の `/health` probe の結果と、その経過時間。 |
| `model` / `context` | `/v1/models` が広告した内容。 |
| `fresh Vision patch budget` | 新しい画像に対して Runtime が許容するパッチ数。 |
| `observations` | **今回の起動以降**のカウンタ。保存ログ全体ではありません。 |
| `last refusal: none` | 起動以降に拒否を観測していない、という意味。保存ログ全体の確認ではありません。 |

## 更新

```powershell
git -C $env:USERPROFILE\src\ds41f-mlx pull
```

そのあと DSH を再起動します。プロファイルは clone を参照しているので、
再インストールは不要です。

## うまくいかないとき

### モデル選択にルートが出ない

DSH の起動出力に次のような行がないか確認してください。

```text
ds41f-mlx: the local route is not mounted; <url> (baseURL of the official DeepSeek
connection "<id>") does not answer as a ds41f-mlx Runtime.
```

接続先は応答したものの、ds41f-mlx Runtime ではなかったという意味です。多くは
公式接続が `https://api.deepseek.com` のままになっています。手順 3 で公式接続を
Runtime に向けるか、プラグイン側の行に `runtime.baseURL` を設定してください。

接続先がまったく応答しない場合は、ルートは登録されたまま「not ready」を報告します。
Runtime を起動すれば、そのまま使えるようになります。

### `no Runtime endpoint is configured` と出る

プラグインの行にも公式接続にも接続先がありません。どちらかに設定してください。
Runtime は通常別マシンにあるため、loopback の既定値はあえて用意していません。

### `the local Runtime is not ready` と出る

`/health` には到達できていますが、`status: ready` と `model_ready: true` 以外を
返しています。Runtime を起動するか、モデルのロード完了を待ってから再試行して
ください。

### 接続が拒否される / タイムアウトする

ホスト名・ポート・2 台の間のファイアウォールを確認してください。リファレンス構成
では Runtime が TCP 8000 で待ち受けています。

### ログはどこにある?

`$DSH_HOME/logs/ds41f-mlx/`（Windows では
`%USERPROFILE%\.dsh\logs\ds41f-mlx\`）。UTC 日付ごとの JSONL で、
`log.maxBytes × log.maxFiles` の範囲でローテーションします。外部への送信は
一切ありません。

## アンインストール

```powershell
dsh plugin --profile <profile> remove dsh-ds41f-mlx
```

続けてプロファイルの `cordis.patch.yml` から `ds41f-mlx` の行（追加した場合は
`llm-deepseek` の行も）を削除し、DSH を再起動します。

## セキュリティ

ds41f-mlx Runtime には**認証がありません**。信頼できる LAN 内でのみ使い、
インターネットへ公開しないでください。受信 TCP 8000 は必要なホストだけに
許可してください。このプラグインは資格情報を送らないため、Runtime に到達できる
利用者は誰でも使えます。

## 任意の設定

- `vision.mode: record`（`log.enabled: true` が必要）を指定すると、送信した画像の
  寸法とパッチ推定値が呼び出し記録に追加されます。offload・再送・ブロックは
  行いません。
- `log.dir` の既定値は DSH ホーム配下です。絶対パスを指定すれば移動できます。
- `status.command: false` で `/ds41f-mlx` を無効化できます。
- 設定キーの一覧は [README（英語）](../README.md#configuration) にあります。

## このリリースでの制限

- 自動の画像 offload はありません。同梱の DeepSeek adapter の画像数・バイト上限の
  経路は残り、最終的な admission は Runtime が判断します。
- request id の相関は通常の HTTP non-2xx 応答のみです。HTTP 200 の後にストリーム内で
  返る拒否には、クライアント側の status / request id がありません。
- 1 プロファイルにつき 1 Runtime、ルート名は固定です。
