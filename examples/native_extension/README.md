# 独立 native 拡張の実例

`nn-native-demo` はコアの C++ ヘッダや内部型を使わず、独自の密配列 DFA と native kernel をビルドします。
Python 側では Encoded の storage owner、Checker、能力、同段階の準備変換、専用 target と backend を登録します。

リポジトリの開発環境を構築後、ルートから実行します。

```sh
uv pip install --no-deps --no-build-isolation -e examples/native_extension
uv run --no-sync pytest examples/native_extension/tests
uv build --project examples/native_extension
```

```python
from naughtynodes.compiler import Compiler
from nn_native_demo.packing import install
from nn_native_demo.backend import DenseBackend

pipeline = Compiler()
install(pipeline)
program = pipeline.compile(machine, target=DenseBackend())
accepted = program.accepts(("a",))
```

`machine` は文字列記号の有限 Boolean acceptor です。backend は EncodedIR の決定性と `DENSE_LOOKUP` 能力を要求します。
Planner は必要に応じて Machine の決定化を先行させ、CSR lowering の後に密配列化を挿入します。
この変更は同じ Encoded 段階の `OptimizationContract` であり、DFA 用 IR 段階を追加しません。

`layout.install_kernel(registry)` で既存の Encoded acceptance registry に実行候補を追加できます。
密配列は不変で、owner が payload を保持します。記号 domain の一致・構築条件・報告資源量を検証し、
native 実行の途中失敗にも完了分の操作数を添付します。

型スタブは nanobind から生成し、wheel に同梱します。CMake は compile_commands.json も生成します。
拡張の Python コードと生成スタブはリポジトリの strict Pyright 検査対象です。

`execution.execution()` は CSR と密配列の候補を登録します。
`runtime.plan(encoded, workload=Workload(queries=1000))` は実行要求時に推定費用を比較し、
決定性・メモリ予算を満たす候補を選びます。推定できない費用は `None`、検査・推定の消費は同じ要求に計上します。
`Evaluation.diagnostics` で選択・除外理由と実体化した変換を確認できます。
`benchmarks/layout_selection.py` は入力規模・問い合わせ回数ごとに別プロセスを起動し、報告 bytes と peak RSS を分けます。

```python
from naughtynodes.encoded.serialization import default_codecs, save, load
from nn_native_demo.serialization import install as install_codec

codecs = default_codecs()
install_codec(codecs)
save(dense_ir, "dense.json", codecs=codecs)
restored = load("dense.json", codecs=codecs)
```

codec の登録は host が明示します。artifact から Python module を自動 import せず、
layout・codec・必要な定義 IDが一致してから native storage を再構築します。
別プロセスでの再読込、未登録 codec、定義不一致、不正 payload は `test_artifact_conformance.py` で検証します。
各 callback は `ArtifactContext` を受け取り、`archive.evaluation` に作業を計上します。
入れ子の domain や因子にも同じ context を渡すため、host の登録と共有関係を維持できます。
`validation.compare_execution()`、`check_storage()`、`check_failure()` を同じテストから利用し、
サンプル比較・構築契約・失敗時の消費量を確認します。テスト結果から Evidence は発行しません。
