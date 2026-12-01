# 実行できるサンプル

リポジトリのルートで [開発環境](../README.md#開発環境) を構築してから実行します。
実行例は入力の構築から実行まで完結し、結果を表示します。可視化例は import でモデルを公開します。

| サンプル | 内容 | 拡張の依存 |
| --- | --- | --- |
| [acceptance.py](acceptance.py) | 構築 → 決定化・最小化 → `DFA.check().require()` → 受理判定 → lowering | なし |
| [showcase.py](showcase.py) | ε を含む acceptor と日本語出力の transducer を CLI で可視化 | なし |
| [graph_properties.py](graph_properties.py) | 性質を合成したモデル宣言 → 不要状態の除去 → 宣言の一括検査 → CSR への証拠移送 | なし |
| [semantic_properties.py](semantic_properties.py) | 有限アルファベット・停止性・Sequential の宣言と、出力の一意性／経路の一意性の区別 | なし |
| [property_evidence.py](property_evidence.py) | カウンタの構築 → 提案された不変条件の独立検証 → 到達部分の証拠を view に束縛 | なし |
| [weighted_composition.py](weighted_composition.py) | 外部 provider の登録 → 重み付き合成 → 出力分布 → lowering | `nn_demo.weighted_configs` |
| [symbolic_pipeline.py](symbolic_pipeline.py) | 区間述語モデルの登録 → 標準の変換・受理判定 → 専用 target へのコンパイル | `nn_demo.symbolic`、`symbolic_lowering` |
| [compiler_infrastructure.py](compiler_infrastructure.py) | 拡張 bundle → 登録した書き換え → 解析 → 多段階パイプラインの保存・再現 → 合成・実体化の費用選択 | `nn_demo.compiler_tools` |

```sh
uv run --no-sync python examples/acceptance.py
uv run --no-sync naughtynodes show examples.showcase:acceptor
uv run --no-sync naughtynodes show examples.showcase:transducer
uv run --no-sync python examples/graph_properties.py
uv run --no-sync python examples/semantic_properties.py
uv run --no-sync python examples/property_evidence.py
PYTHONPATH=examples/extension/src uv run --no-sync python examples/weighted_composition.py
PYTHONPATH=examples/extension/src uv run --no-sync python examples/symbolic_pipeline.py
PYTHONPATH=examples/extension/src uv run --no-sync python examples/compiler_infrastructure.py
```

`PYTHONPATH` は同梱の独立パッケージ `nn_demo` を読み込むための指定です。
拡張がインストール済みなら省略できます。サンプル自身は import path を変更しません。

`compiler_infrastructure.py --save /tmp/nn-pipeline.json` で初期 IR・変換列・予算を保存し、
`--replay /tmp/nn-pipeline.json` で新しい host に読み戻せます。両方とも上記と同じ `PYTHONPATH` を使います。
合成例の費用式は動作確認用の推定です。実際の Boolean product と有限表への実体化を選び、結果も実行します。

host を共有する例は「host 作成 → 必要な部品の登録 → `host.runtime(factory)` → モデル構築 → 操作」の順に書いています。
合成するモデルには同じ runtime インスタンスを渡します。通常の問い合わせは意味上の記号を受け取り、
変換・問い合わせ・lowering は共有した `Evaluation` に費用を計上します。
`lower()` が返す遅延計画は、最後の `request.snapshot(encoded)` で実行・検証しています。

`Model.check(source).outcomes` は宣言した要求ごとの `Proven`／`Refuted`／`Unknown` を返し、
`.require()` はすべて成立した場合だけ元の IR に証拠を束縛します。決定化などの変換は明示した操作です。
既存の証拠を使う場合は `Model.view(source, proofs=...)`、解析器が提案した候補を検証する場合は
`host.checkers.verify(source, verifier=..., payload=...)` を使います。

拡張を書く側の実装と契約は、[Python 拡張](extension/README.md) と
[独立 native 拡張](native_extension/README.md) を参照してください。
provider、kernel、Checker、adapter は役割ごとに登録し、Checker の信頼は host が明示します。
