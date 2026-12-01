# 配布とリリース

`naughtynodes` の PyPI 配布は `.github/workflows/release.yml` が担当します。
API と保存形式はまだ試作段階です。利用側ではリリースを固定し、更新時に互換性を検証してください。

## 対応範囲

通常の GIL 付き **CPython 3.12、3.13、3.14、3.15** の各版について、次の wheel を作成します。

| OS / ABI | CPU | wheel の最低 OS / libc |
| --- | --- | --- |
| Linux / manylinux | x86_64、aarch64 | glibc 2.28 |
| Linux / musllinux | x86_64、aarch64 | musl 1.2 |
| macOS | x86_64、arm64 | macOS 11.0 |
| Windows | AMD64 | x64 版 Windows（Python 自体の対応 OS が必要） |

合計 **28 wheel と 1 sdist** です。CPU ごとに同じ CPU の runner でビルド・実行検証します。
macOS 11.0 は wheel の deployment target です。CI の実行環境は macOS 15 であり、
古い macOS の実機動作を毎回検証するものではありません。
Python 自体が要求する最低 OS バージョンも満たす必要があります。

PyPy、free-threaded CPython、32 bit、Windows ARM64 は現時点の検証・配布対象に含みません。
`requires-python = ">=3.12"` は将来の Python を排除しない指定であり、
未検証の将来バージョンまで対応を保証する指定ではありません。

wheel には C++20 native 拡張、生成した `_native.pyi`、`py.typed`、MIT ライセンスと
同梱ライブラリの通知を含めます。利用者に C++ コンパイラは不要です。
対応 wheel がない環境で sdist からビルドする場合は、C++20 コンパイラが必要です。
CMake 3.26.1 以上、Ninja、nanobind、scikit-build-core はビルド時に解決します。

## 初回に設定すること

GitHub と PyPI の対応付けだけを設定します。API token を Secrets に保存する必要はありません。

1. このコードを GitHub リポジトリに配置し、Actions を有効にします。
2. リポジトリの Settings → Environments で **`pypi`** を作成します。
   Deployment branches and tags では公開用の `v*` タグを許可します。
3. PyPI にログインし、初回はアカウントの Publishing で pending publisher を追加します。
   プロジェクトが既に自分のアカウントにある場合は、そのプロジェクトの Publishing で追加します。

| PyPI の設定欄 | 値 |
| --- | --- |
| PyPI project name（初回のみ） | `naughtynodes` |
| Owner | 実際の GitHub ユーザー名または organization 名 |
| Repository name | 実際の GitHub リポジトリ名 |
| Workflow name | **`release.yml`**（パスや表示名 `Release` ではなくファイル名） |
| Environment name | **`pypi`** |

pending publisher は初回の正常な publish でプロジェクトを作成します。
名前の予約にはならないため、PyPI 上の `naughtynodes` の利用可否は登録時・公開時に確認してください。
設定の詳細は [PyPI の初回 Trusted Publisher 手順](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
と [既存プロジェクトの設定手順](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) を参照してください。

## リリースの流れ

まず Actions の **Release → Run workflow** で全環境のビルドを試せます。
手動実行はタグを選択した場合も公開せず、検証済み配布物を `distributions` artifact として保存します。

公開する場合は `pyproject.toml` の `project.version` を更新し、`uv lock` を実行します。
外部拡張サンプルの `naughtynodes==...` 依存も同じ版へ更新してください。
変更をコミットしてから、対応する `v` 付きタグを push します。初回の例は次のとおりです。

```sh
git tag v0.1.1
git push origin v0.1.1
```

ワークフローは次の順序で処理します。

1. 3 OS × 4 Python の開発環境テストと、lint・型・モジュール境界の検査を実行します。
2. タグと `project.version` の一致を検査し、sdist を一度だけ作成します。
3. その sdist を各 runner で展開し、cibuildwheel で全 wheel を作成・修復します。
   テスト用ファイルは作業ディレクトリではなく `{package}` から参照します。
   `scripts/wheel_tests.py` がテストの作業ディレクトリを設定し、Windows のドライブの違いも扱います。
   wheel の通常インストールを確認し、native 拡張サンプルもビルドして、テスト一式を実行します。
   POSIX 専用テストは Windows で、Node.js がない環境では ECMAScript 実行比較がスキップされます。
4. 全成果物を集め、28 組み合わせの欠落・重複、版、native 拡張、型情報、ライセンス、
   作業ファイルの混入、PyPI メタデータを検査します。
5. 全検査が通ったタグの push だけが `pypi` environment に入り、検証した同じ成果物を
   **`uv publish --trusted-publishing always --check-url https://pypi.org/simple dist/*`** で PyPI に公開します。

OIDC の `id-token: write` は公開 job だけに付与します。公開 job ではソースを checkout せず、
ビルドやプロジェクトのスクリプト実行もしません。
仕組みは [uv の GitHub Actions での公開手順](https://docs.astral.sh/uv/guides/integration/github/#publishing-to-pypi)
に従っています。Trusted Publisher の設定不一致は公開失敗となり、token 認証へフォールバックしません。

PyPI の既存バージョンのファイルは置き換えられません。内容を変更したら新しいバージョンとタグを使います。
通信断などでアップロードの一部だけが終わった場合は、同じ実行の公開 job を再実行します。
uv は既に存在する同一ファイルを確認してスキップするため、ビルド済み artifact を使って再開できます。
同じ版を別のビルドで作り直して再公開する運用は避けてください。

## ローカルで配布物を確認する

```sh
uv build --no-sources --out-dir dist/check --clear
uv run --no-project python scripts/release.py check dist/check
uvx --from twine==6.2.0 twine check --strict dist/check/*
uv publish --dry-run --trusted-publishing never dist/check/*
uv run --isolated --no-project --with ./dist/check/naughtynodes-0.1.1.tar.gz python scripts/smoke_test.py
```

最後のコマンドは sdist から隔離環境へビルド・インストールします。
wheel を直接確認する場合は `--with` に、その Python・OS に対応する `.whl` のパスを指定します。
通常の `uv build` ではそのマシンの wheel だけが生成されます。全 OS の配布には Actions を使います。
`dist/check` はローカル確認専用です。古い版やローカル確認用ファイルを混ぜた `dist/` 全体を公開しないでください。
ローカル環境には GitHub OIDC がないため、Trusted Publishing による公開は Actions 上で行います。

## bpe2regex から利用する

PyPI への公開成功後、bpe2regex 側で次を実行します。

```sh
cd ~/Desktop/dev/bpe2regex
uv add "naughtynodes==0.1.1"
```

これで bpe2regex の `pyproject.toml` と `uv.lock` に PyPI 依存が追加されます。
Python 3.14 に合う wheel が選択されるため、利用側で naughtynodes の C++ ビルドは不要です。
`examples/reir_extension` の `nn_reir` はユーザー側拡張の例であり、naughtynodes の wheel には含めません。
REIR を bpe2regex に組み込む場合は、その拡張コードを利用側で管理します。

## 対応バージョンを増やすとき

`pyproject.toml` の Python classifiers と `tool.cibuildwheel.build`、
`checks.yml` の Python matrix、この文書の対応表を揃えます。
OS / ABI を追加する場合は `release.yml` の runner matrix と `scripts/release.py` の
`PLATFORMS` も更新します。完全性検査は classifiers と platform の直積を要求します。
ビルドツールの更新時は、手動 Release 実行で全成果物を検証してからタグを作ります。
