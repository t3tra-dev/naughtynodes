# nn-reir: naughtynodes のユーザー拡張

REIR の演算と意味をこのパッケージで定義し、式・解析・書き換え・パイプライン・探索の機構を
naughtynodes から利用します。コアから nn_reir への import はありません。
配布単位も `nn-reir` として独立しており、依存は `naughtynodes==0.1.0` だけです。

## 利用例

リポジトリのルートから実行します。

```sh
PYTHONPATH=examples/reir_extension/src uv run --no-sync python examples/reir_compiler.py
PYTHONPATH=examples/reir_extension/src uv run --no-sync python examples/reir_compiler.py --save /tmp/reir.json
PYTHONPATH=examples/reir_extension/src uv run --no-sync python examples/reir_compiler.py --replay /tmp/reir.json
uv build --wheel examples/reir_extension
```

Python からは次のように使えます。

```python
from nn_reir import Builder, IR, emit
from nn_reir.compiler import install, recipe
from naughtynodes.foundation import Evaluation

evaluation = Evaluation()
host = install(evaluation).host
builder = Builder(host.context, evaluation)
root = builder.alternate(builder.literal(b"alpha"), builder.literal(b"alphabet"))
source = builder.finish(root)
result = host.runner().run(source, recipe(factoring=True), evaluation)
assert isinstance(result, IR)
print(emit(result, evaluation).pattern)
```

`Builder.trie((bytes, rank), ...)` は rank lookup を直接構築します。
`bridge.import_expression(old_root, context, evaluation)` は既存 bpe2regex の式を取り込みます。
どちらも source 化すると `Source(pattern, capture_ranks, boundary_groups)` を返します。
capture の番号は共有 DAG ノードではなく、実際の出力中の出現位置ごとに付けます。

## 置き換える範囲

| 既存の責務 | 拡張の実装 | 利用する共通機構 |
| --- | --- | --- |
| Never／Epsilon／CharSet／Literal／Concat／Alternate／Repeat | `ir.py` の schema・Builder | Type、variadic OpSchema、RegionBuilder、Stage、Transaction |
| 正規化 | `normalize.py` の pattern | Patterns、rewrite_region、固定点と原子的な公開 |
| 共通 prefix／suffix の発見 | `factoring.py` | 同じ pattern driver と実際の出力費用による候補選択 |
| nullable・first／last・幅・marker 数・出現数 | `analysis.py` | fold_region、Analysis／Checkers |
| 微分、Boolean 言語演算 | `derivative.py` | fold_dag、出力を保つ商、共通の状態消去 |
| 終端出力を保つ DFA 最小化 | `automata.DFA.minimize()` | machine.quotient.minimize_outputs、old-to-new map |
| DFA から式への変換と消去順探索 | `automata.eliminate_dfa()` | 半環と KleeneStar、SCC、bounded beam search |
| 出力の費用 | `automata.py`、`factoring.py` | Objective、select、beam_search。完成物の圧縮サイズと途中の proxy を分離 |
| rank 出力と Boundary | 別の意味型、`ordered.py`、`source.py` | 共通の構築・解析・書き換え driver |
| 正規方程式、共有 selector | `equations.py` | 独立 Stage、Region の DAG、参照検査、Request の反復実行、RegionCodec |
| BPE の lazy quotient から新方程式への構築 | `bpe.from_canonical_quotient()` | 上記の module。旧 REIR の式・selector クラスは不要 |
| 登録・調査・保存・再現 | `compiler.py` | Registration、Extensions、PipelineRunner、TracePolicy、Reproducer |

`recipe(boolean=True, factoring=True)` は正規化、Boolean lowering、費用を比較する factoring を実行します。
最大書き換え回数・最大微分状態数は invocation の options、全体の資源上限は Evaluation で指定します。
状態消去は明示的な小さいグラフに適用し、暗黙の selector に有限表への展開を要求しません。

byte 語彙、merge 親の復元、persistent adjacency、lazy quotient の BPE 固有アルゴリズム、
rank encoding、前処理、heap BPE runtime は引き続き bpe2regex の責務です。
特に既存の pretokenizer を maximal-munch lexer に変えることはしていません。

## 意味と制約

通常の byte 言語と、独立記号 Boundary を含む言語は、和の可換性・冪等性を使えます。
tagged は順序付き出力なので、選択肢の並べ替えや重複除去を行いません。
OpSchema の pure は副作用がないことを意味し、これらの代数法則とは別です。

純粋な可変長 fragment と、その後ろの異なる出力候補の組合せは、バックトラック順序への依存を
生むため保守的に拒否します。固定長 prefix の trie、または後続出力が一定の構造を受け付けます。
tagged の繰り返しと、tagged／marked の混在も意味を宣言していないため拒否します。
Boundary を source の空 capture に変換するには、すべての受理経路の marker 数がちょうど 1 必要です。
幅・nullable の解析は byte への射影についての値で、Boundary 自体はその射影で幅 0 です。

Boolean complement はバイト列の言語の補集合です。文字クラスの補集合とは異なり、例えば `complement(a)` は
空語と `aa` を受理します。Boolean 演算は明示的な微分 DFA と状態消去を通してから source 化します。
方程式の負の再帰は単調な格子上の反復で解かず、参照までに正の byte 消費があることを検査します。
暗黙の selector も非空トークンを消費します。評価は Request で反復実行し、Python の再帰深度に依存しません。
これは端点集合を返す正確な参照実行で、全量に対する高速な tokenizer の保証ではありません。

source は Python の bytes regex で実行できる ASCII 構文です。ECMAScript で使う場合の byte と
文字コード単位の対応、エンジンの呼び出し、artifact 形式は target 側で定義します。
文字列化は共有 DAG の展開サイズを先に測り、既定では 5,000,000 byte で停止します。
PCRE2 subroutine 出力、一般のタグ付き閉路の意味論、全量 BPE の単一境界 regex 化は実装していません。

探索は元の候補を必ず残し、最終費用で悪化する候補を採用しません。途中の proxy は枝刈り専用です。
全探索や大域的な最適性は保証せず、探索の上限と資源予算の超過を区別します。
圧縮器や artifact 費用を変更する場合は `measure=` を渡します。BPE 固有の artifact 費用もここに置けます。

パイプラインの metadata は上位が入力 hash・拡張版を指定する欄です。MANIFEST はこの例の意味の版を表し、
ソースコードや実行環境全体の自動 fingerprint ではありません。snapshot 保持無しの trace も
Evaluation 内の結果共有やプロセスの peak RSS まで制限するものではありません。

## 実ワークロードでの確認

`check_bpe2regex.py` は bpe2regex と nn-reir を同じ環境にインストールして実行します。
既存リポジトリを書き換えずに、rank regex と boundary regex を新しい式から生成し、
bpe2regex の実 runtime に渡して参照 BPE の token ID・span と比較します。
全量の方程式は lazy quotient から直接新しい Stage に構築し、旧 REIR を経由しません。

```sh
# naughtynodes のルートから、ワークロード専用の環境を作る例
uv venv --python 3.14 /tmp/nn-reir-workload
uv pip install --python /tmp/nn-reir-workload/bin/python -e . -e examples/reir_extension -e ../bpe2regex tiktoken==0.14.0
/tmp/nn-reir-workload/bin/python examples/reir_extension/check_bpe2regex.py --full-r50k
```

語彙は bpe2regex の pinned loader を使います。未キャッシュならその取得が必要です。
この変更で確認した結果は次の通りです。

| ワークロード | 比較 | 結果 |
| --- | --- | --- |
| 3 byte・7 merge の toy | 長さ 0〜7 の 3,280 入力。旧式の取り込み、rank regex、boundary regex、方程式 | token ID・span 一致 |
| r50k の先頭 10 merge | 固定入力・乱数入力 206 件。rank regex、boundary regex、方程式 | token ID・span 一致 |
| r50k の全 50,000 merge | 206 件。rank regex と方程式。別 Context への module 復元も実行 | token ID・span 一致 |

全量は 14,424 方程式、14,425 selector、13,902 unique cone、369,041 cone 参照です。
724,892,544 cell 相当の商の遷移表を実体化せず保持・復元できました。
これらは実行した入力群での比較であり、全入力の意味同値性の証明や性能保証ではありません。

使用した Python 3.14.5 と NumPy 2.5.2 の併用環境では、終了時に nanobind の leak 警告も観測しています。
`import numpy; import naughtynodes` のみでも再現し、REIR を実行しない場合にも出ます。
この環境の終了処理の問題は未解決です。上記の計算と比較は正常終了しています。
