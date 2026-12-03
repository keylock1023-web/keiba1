# 南関競馬 AI勝率予測 & パドック買い目アプリ（Streamlit Community Cloud / iPhone 版）

自宅PCの電源を切った状態でも、iPhone の Safari（ホーム画面アプリ化）から南関東4競馬場（大井・川崎・船橋・浦和）のレース予測・パドック評価反映・勝負レース厚め買い目提案を使える軽量デプロイパッケージです。

---

## デプロイ手順（無料・Git コマンド不要・約5分）

### 手順1：GitHub に新しいリポジトリを作る
1. [GitHub](https://github.com/) にログイン（アカウントがない場合は無料作成）。
2. 右上の **「＋」→「New repository」** をクリック。
3. Repository name に `nankan-keiba-ai` などを入力し、**Private（非公開）** を選択して **Create repository** をクリック。

### 手順2：この `cloud_deploy` フォルダの中身をアップロード
1. 作成されたリポジトリ画面の **「uploading an existing file」** リンクをクリック。
2. Windows エクスプローラーで `horse_racing_predictor\cloud_deploy` を開き、**中の全ファイル・全フォルダ**（`mobile_app.py`, `requirements.txt`, `packages.txt`, `src`, `config`, `models_portable`, `.streamlit`, `README.md`）をまとめてブラウザへドラッグ＆ドロップ。
   - ※ フォルダごとドラッグ＆ドロップ可能です（合計約 5MB 未満なので数秒で終わります）。
3. 下の **「Commit changes」** をクリック。

### 手順3：Streamlit Community Cloud で公開
1. [Streamlit Community Cloud](https://share.streamlit.io/) を開き、**「Continue with GitHub」** でログイン。
2. **「Create app」→「Deploy a public app from GitHub」**（または Private repo を許可して選択）をクリック。
3. 以下を選択して **「Deploy!」** をクリック：
   - **Repository**: `あなたのID/nankan-keiba-ai`
   - **Branch**: `main`
   - **Main file path**: `mobile_app.py`
4. 2〜3分待つと専用URL（`https://〜.streamlit.app`）が発行されます。

### 手順4（任意）：自分だけのパスワードロックを掛ける
- Streamlit Community Cloud のアプリ管理画面 → **Settings → Secrets** に以下を1行貼って保存するとログイン画面が付きます：
  ```toml
  APP_PASSWORD = "好きなパスコード"
  ```

### 手順5：iPhone のホーム画面にアプリとして追加
1. 発行された `https://〜.streamlit.app` を **iPhone の Safari** で開きます。
2. 画面下の共有ボタン（□↑）→ **「ホーム画面に追加」** をタップすれば完了です！
