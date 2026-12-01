# nn-demo

本体を変更せずにモデル・Op・checker・kernel・lowering・backend を追加する独立パッケージです。
`uv build --project examples/extension` で wheel / sdist を作れます。

`nn_demo.compiler_tools` は共通コンパイラ機構の試作を一つの host に登録する例です。
依存を持つ extension bundle、Boolean の重複和を除く pattern、記号出現の dataflow analysis、
書き換えから Encoded までの明示的な pipeline と入力 codec を提供します。
[compiler_infrastructure.py](../compiler_infrastructure.py) で保存・別プロセス再実行と、
問い合わせ回数による遅延／実体化 product の費用選択を確認できます。
各 host は独立した Context と Checkers を持ち、読込時に記号の定義を検査します。

`nn_demo` の言語式サンプルは `twice` Op を既存原子へ展開し、条件付き kernel と JavaScript module backend を登録します。

`nn_demo.symbolic` は signed int64 の区間述語を使う Boolean acceptor です。
入力を有限 alphabet へ列挙せず、和・積・補集合で guard を組み合わせます。
`Guard` / `Effect`、MachineIR、標準の kernel 選択と checker の信頼境界を再利用します。
kernel と target runtime は拡張契約を検証する Python の参照実装です。

実行方法は [サンプル一覧](../README.md) を参照してください。

| 利用例 | 拡張側の実装 |
| --- | --- |
| [区間述語モデルのコンパイル](../symbolic_pipeline.py) | [モデル・能力・kernel](src/nn_demo/symbolic.py)、[段階間 adapter](src/nn_demo/symbolic_lowering.py)、[target](src/nn_demo/symbolic_target.py) |
| [重み付き provider の合成](../weighted_composition.py) | [後続取得・終端結果・有限列挙](src/nn_demo/weighted_configs.py) |

`SymbolicBuilder.finish()` は標準の `ExistentialAcceptor[int]` を返します。
独自の builder・domain・区間アルゴリズムは拡張側に置き、通常の受理・合成・変換 API を使います。
host で使う部品と信頼を登録してから runtime を束縛し、モデル構築時に渡します。

```python
from nn_demo.symbolic import execution
from nn_demo.symbolic import install as install_algorithms
from nn_demo.symbolic_lowering import install as install_lowerings

from naughtynodes.compiler import Compiler
from naughtynodes.properties import Checkers

host = Compiler(checkers=Checkers())
install_algorithms(host.planner, host.checkers, trusted=True)
install_lowerings(host)
runtime = host.runtime(execution)
```

`SymbolicBuilder(context, runtime=runtime)` に渡すと、変換後のモデルも同じ設定を引き継ぎます。
runtime を省略した builder は、区間 kernel と信頼済みの区間 Checker を共有するサンプル既定の構成を使います。
`host.runtime(factory)` は標準・外部の factory に同じ Planner と Checkers を渡します。
部品の登録後に呼び出し、返されたインスタンスをモデル間で共有します。呼ぶたびに factory が実行されます。
`install_algorithms()` は各操作の候補を `planner.kernels.register(kernels)` で登録します。
表層の合成・変換と Compiler の準備変換が同じ候補を使います。
性質を確立する Checker は host が明示的に登録し、runtime を渡しただけでは信頼を追加しません。

relation から能力への対応は、型注釈を持つ factory で登録できます。Machine 段階・body・relation の
検査は `machine.capability()` が担当し、provider の計算と意味上の被覆範囲は実装側が担当します。

```python
from nn_demo.symbolic import IntervalLabels, IntervalRelation, Intervals

from naughtynodes.machine import capability
from naughtynodes.machine.labels import LabelSource, install_label_checkers

def labels(relation: IntervalRelation) -> LabelSource[Intervals]:
    return IntervalLabels(relation)

install_label_checkers(host.checkers, capability(labels), trusted=True)
```

この登録だけで標準の決定性・有限性・完全性などの解析を共有できます。
独自モデルの宣言も `MyModel.check(source, checkers=host.checkers).require()` で検査できます。
factory は provider を束縛するだけとし、探索や述語演算は `Evaluation` を受け取る provider のメソッドに置きます。

checker の信頼は host が `trusted=True` で指定します。未信頼の結果から Evidence は発行しません。
機械の型は既存 MachineIR、配置は専用 Encoded layout、target は独立した IntervalProgramIR です。
`symbolic_lowering` だけがこの 3 段階を接続します。backend は `NEEDS_LOWERING` を返し、
Compiler が登録済みの bytecode adapter を選んでから実行します。
入力型、guard の domain、state の scope、未登録の経路、予算不足、同順位の競合をテストしています。

区間述語は `PredicateAlgebra` の積・差・空判定・代表要素を提供し、有限集合述語と同じラベル分割を使います。
`automata.product(left, right)` は同じ ε-free Boolean product を使い、交差が空でない到達状態対だけを
問い合わせに応じて構築します。全体が必要な変換は外部の builder で有限表を公開し、整数区間の全列挙は不要です。
`BooleanSource.open` は要求に応じて後続を取得する cursor を提供します。
cursor は `close()` を実装し、開いた消費側が成功・失敗の両方で終了処理を行います。
`close()` は冪等とし、open が返る前に失敗した場合は provider が取得済み資源を解放してください。
候補検査の cursor は検査内で閉じます。実行では選択済み provider から開き直し、完成済みの ε 閉包グラフは再利用します。
公開した述語・代数・witness は、cursor の終了後も利用できる不変な所有者を保持してください。
`BooleanEnumeration` と `BooleanBuilder` は有限列挙と結果構築の独立した能力です。
`install_product(registry, source, builder=builder)` は因子の列挙器を必要としません。
合成全体の cursor から予算内で到達閉包を確認し、完成したグラフだけを列挙結果として返します。
`enumerate_reachable()` は自身が生成する状態表と辺を計上します。provider は内部の探索・格納を計上し、
共有述語や同じ config handle を列挙側で複製しません。完成した列挙結果は同じ要求内で共有できます。
この関数は cursor を借用するため、呼び出し側で `closing(cursor, evaluation)` などを使って終了処理を保証します。
有限グラフから cursor を作る場合は `enumerated_source()` で接続します。
共有の等価性検査も cursor を用い、ε-free の合成では反例の探索前に全到達部分を列挙しません。
その実行には到達 config の有限性の証拠を別途要求し、cursor の提供だけでは有限性を推測しません。
builder は `validate_graph()` で domain 内のラベル・通常辺・ε 辺・終端位置を検査します。
有限記号表は ε 辺を保持し、区間表は ε 辺を含むグラフを明示的に拒否します。
決定性・有限性は同じ scope の入力の証拠から導出でき、証拠の対象と合成因子の対応を検査します。
ラベル解析による決定性・完全性・有限性は共通の解析結果を再利用し、到達部分の結果を全 config へ広げません。
接続先だけを比較する決定性 Checker は、出力のない Boolean 受理の意味論に限定します。
出力・重みなどの意味論には完全な遷移結果を検査する Checker が必要です。有限範囲と被覆の解析は引き続き共有できます。
graph・cursor の入力 domain は対象 snapshot と一致させます。Boolean アルゴリズムは受理言語の観測も
確認します。ε 列挙を含め、異なる記号対応を返す能力を直接接続せず、専用 adapter を使ってください。
述語の演算は共通の Evaluation を受け取り、内部走査・区間生成・途中失敗までの費用を計上します。
能力の登録束を使うアルゴリズムは `Capability.prepare(snapshot, evaluation, check)` で適合性を確認できます。
`check(provider, evaluation)` は必要な演算・法則・前提を検査して準備結果を返します。
`Semiring.require()` も法則の未申告を `MissingImplementation` として報告します。
Checker は別の候補を試し、判定できる候補がなければ未対応による Unknown を返します。
不正な重み・構築契約違反・資源超過を、法則不足へ読み替えないでください。
未実装・前提不成立なら次の登録へ進み、契約違反や資源不足は伝播します。試行の費用は同じ要求へ残ります。
標準の述語による決定化・最小化・product・等価性検査もこの手続きを使い、検査済みの準備結果を実行と共有します。
`checkers(registry=existing, trusted=True)` で有限 native 用 Checker と同じ registry に追加できます。
Encoded の bytes も `StorageContract` の構築検証と所有権・byte 数の観測を通して公開します。
query kernel の `Kernels` は `inputs=...` に入力表現の識別子を、`result=ResultContract(...)` に結果契約を宣言します。
`Execution` の `inputs`／`result` には問い合わせ側の表現識別子を指定します。
結果対応の `Correspondence` は `accepts=...` と `result=...`、入力対応は `accepts=...` と `produces=...` を持ちます。
各対応と実行側の表現がつながらない候補は除外されます。型注釈だけで値表現を推測することはありません。
その callback は観測結果の Type・値・Evaluation を受け、値の domain と表現を検査し、内部走査を計上します。
snapshot が所有する表現を使う場合、Kernels の `inputs`／`result` には snapshot と Evaluation から契約を返す factory を渡せます。
scalar codec は `ScalarEncoding(..., interpretation=DefinitionKey(...))` で内部値の解釈を宣言します。
標準の記号番号・固有の scalar 値を使う場合は `CANONICAL_SCALAR`、別の番号付けには別の識別子を使います。
上下限は独立した値域の制限です。`encoding.format(container)` の識別子を入力対応・結果 observer にも渡せます。
canonical な有限記号・整数イベントの範囲は意味型の値域を超えられません。config の束縛は既知の domain 全体と一致させます。
語の facade は codec の解釈を問い合わせへ束縛します。直接の `Execution.plan()`／`stream()` も具体的な表現を指定できます。
語の provider の `input_encoding` は受入範囲、`output_encoding` は遷移・終端の出力保証です。
一括実行は実際の入力語が受入範囲に入る候補を選びます。合成では前段の出力範囲を後段が受け取れる必要があります。
stream の開始には意味上の入力全域の被覆が必要です。未知の入力型・独自解釈は `input_universe: ScalarEncoding` で
全域を宣言してください。標準の canonical domain は型から取得できます。空の初期入力だけでは適合性を判断しません。
選ばれた provider を契約と実行で共有し、候補の準備では `open()` を呼びません。
独自の kernel 登録束も `Kernels` の `prepare` callback で同じ境界へ接続できます。
callback は `(registry, snapshot, evaluation, accept)` を受け取り、各候補の束縛済み登録束を `accept(bound)` に渡します。
この検査は表現の接続と問い合わせへの適合性を扱います。通過した同じ operation・stage の登録束を返し、
選択後の実行に同じ provider と契約を使います。適合性検査中は問い合わせ本体を実行しません。
例えば cost 出力の `RESULT` は、別の出力 domain を持つ `CostOutputs` の公開を拒否します。

`nn_demo.counting.CountingRelation` は自然数重みを持つ有限グラフです。
各入力で有効な経路の重みを乗算し、合流する経路を加算してから終端重みを適用します。
同じ辺が二つあれば両方を数えます。Boolean の和の冪等性による簡約は利用できません。
`MachineIR.from_relation()` に接続できますが、観測は受理言語とは異なる集約重みであり、Boolean 用の変換は拒否します。
参照実行と `counting_lowering` の native lowering を同じ重み観測契約で比較しています。

```python
from nn_demo.counting import CountingRelation, WeightedArc
from nn_demo.counting_lowering import install
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import weight
from naughtynodes.machine.repr import MachineIR

domain = FiniteSymbols[str](("a",))
relation = CountingRelation(
    domain.type, 0, (0, 3),
    ((WeightedArc(0, 1, 2), WeightedArc(0, 1, 2)), ()),
)
pipeline = Compiler()
install(pipeline)
encoded = pipeline.lower(MachineIR.from_relation(relation), to=EncodedIR)
assert weight(encoded, (0,)) == 12  # (2 + 2) * 3
assert weight(encoded, ()) == 0
```

表現と adapter は外部パッケージが持ち、標準 Compiler はこのモデルを import しません。
adapter が共有の `natural_weight_schema` を検査し、専用の `natural-weight-csr` へ配置します。
native は任意精度の自然数で積と和を計算します。ゼロ重みと終端重みも保持し、uint64 を越えても切り詰めません。
`WeightedArc(None, target, weight)` で ε 遷移を表し、`counting_epsilon.eliminate()` が非巡回な ε 部分を除去します。
`EpsilonAcyclic` と `EpsilonFree` は Checker から検査でき、前者が成立する場合だけ有限和で除去します。
lowering がこの遅延パスを挿入し、native は ε-free の表を実行します。終端の ε 閉包は終端重みに反映します。
ゼロ重み・到達不能を含む ε 閉路は、現時点のアルゴリズムでは拒否します。発散と予算不足を同一視しません。
重み付き決定化や任意 Semiring の閉包演算は実装していません。
計画作成時には実体化せず、`weight()` の要求で lowering と実行を行います。
参照実行も `Semiring.add`・`multiply` に同じ Evaluation を渡します。演算は整数の桁数に応じた費用を、
モデルは集約領域・行・索引を計上し、大きな整数や途中失敗でも byte 予算を検査します。

`nn_demo.weighted_configs.Periodic` は、遷移表を持たず剰余計算で後続を返す外部の重み付き出力モデルです。
`Periods` は二つの provider を `WeightedComposition` で合成し、`CONFIGS` が問い合わせ能力を公開します。
`weighted_configs.install(planner)` は Machine の `WEIGHTED_CONFIGS` と `WEIGHTED_ENUMERATION` に
それぞれ `CONFIGS` と `ENUMERATION` を登録します。
`host.runtime(standard.weighted_transduction)` は同じ登録から実行候補を作り、
必要な config の行だけを native の集約へ渡します。
参照側の `machine.weighted_output.execution_kernels(CONFIGS)` と同じ出力分布になることを検証しています。
百万以上の周期を二つ合成しても、空入力の問い合わせは状態予算 100 で実行できます。
全到達部分の有限列挙は別の能力として明示します。共有 host の lowering もこの登録を参照し、
低水準のアルゴリズムを直接使う場合は `materialize(..., capability=ENUMERATION)` と指定できます。
問い合わせ能力だけから全列挙できるとは扱いません。provider は不変な所有者を保持し、各 callback の独自計算を計上します。
traversal は `close()` を実装します。実行・実体化・合成の共通境界が成功時と失敗時に一度だけ呼び、資源を解放します。
`open()` 自体が失敗した場合、まだ返却していない資源は provider が解放します。終了処理は予算不足でも省略しません。


`nn_demo.lexical.Expansion` は入力記号の展開と位置対応の例です。
`InputCorrespondence` は符号列と元記号の境界を `AdaptedInput` として返します。
結果の `Correspondence` はその問い合わせの境界を受け取り、token の範囲・失敗位置を復元します。
`tests/test_input_provenance.py` は `p → ab` と `qr → ab` の結果を元入力上で区別し、
複数段の対応、繰り返し実行、参照 lexer との比較、途中失敗の資源計上を検証します。
途中の符号位置に元記号の境界がなければ、この adapter はその観測を拒否します。
`ExpansionStream` は未確定部分の元境界と絶対位置を保持し、確定済みの対応を prefix ごとに解放します。
`tests/test_stream_correspondence.py` は同じ Execution 経路で全 chunk 境界・最長一致・空 chunk・skip・EOF を検証します。
複数の stream は継続状態を共有せず、途中の契約違反・資源不足時には閉じます。
この範囲の結果復元は `prefix_safe=True` を宣言します。複数 chunk の結果をまとめる場合は
`ResultContinuation` が未確定結果を保持し、`ObservedChunk.position` までだけ入力対応を解放します。
`tests/test_result_continuation.py` は A・B の token を AB にまとめる対応と長さが変わる入力の接続を検証します。

`word_adapter.WrappedWords` は外部の Machine provider、`boxed_words.Box` は独立した Encoded layout です。
`word_adapter.install(planner)` は因子の lowering と、Machine・Encoded それぞれの `WORD_STEPS` の provider を登録します。
Machine は `word_adapter.STEPS`、Encoded は `boxed_words.STEPS` を使い、段階をまたいで能力を流用しません。
登録後に `runtime = host.runtime(standard.transduction)` で束縛すれば、facade ごとの provider 指定は不要です。
合成は同じ Planner で因子を lower し、入力・出力の値表現を検査します。
同じ元 IR でも要求する記号解釈や範囲が違えば、lowering の結果を別に選びます。同じ条件の配置は共有します。
語合成は先頭実装の受入範囲を条件として保持し、外側の出力保証でも満たせます。
合成が保持する代替 provider の resolver は、host が純粋な定義として固定します。
一括実行は実入力、stream は入力全域に適合する候補を、継続状態を開く前に選びます。
`boxed_words.CODEC` を host の Codecs に登録すると、pipeline の中でも同じ ArtifactContext で保存できます。
Box の StorageContract は自身の Resident と内側の子所有者を別に宣言し、共有した資源列を複製しません。
codec が完成した子 snapshot を必要とする場合は `archive.snapshot()` で定義ごとの共有を保持できます。
`tests/test_pipeline_artifacts.py` は別プロセスでの再読込、共有因子、独立した記号型の codec、拡張の欠落を検証します。
有限化の準備変換も同じ Planner に登録できます。`tests/test_word_comparison.py` は外部の語 provider を
有限表・register・合成と比較し、反例を元の入力 snapshot に束縛する導線を検証します。


`config.propose_bounds(snapshot, evaluation)` は定数から区間候補を提案する外部解析例です。
候補が妥当かは標準の `validate_bounds` が初期化と各更新について検査します。
提案は `Certificate` であり、`Checkers.verify_certificate()` を通るまで Evidence ではありません。
拡張の abstract / normalize 規則は host が `ConfigTrust` で承認した具体的な実装だけを使います。
承認は `install(..., trust=...)` / `install_bounds_verifier(..., trust=...)` に渡し、証拠に前提として残します。
`symbolic.IntegerInputs(integer_domain(context))` は同じ int64 domain を RegisterMachine の入力に使い、
入力値の保持・比較を記号の列挙なしで行います。native register lowering の有限記号番号条件とは独立です。

`stack_fields.StackExpressions` は `Word` を config の値として保持する `ValueEncoding` と、
非空判定・先頭取得・pop・push の `ConfigRule` を提供します。`ConfigField(name, ops.type)` と
`builder(values=(ops.encoding,), expressions=ops.rules)` で通常の register builder へ接続します。
二つのフィールド間で先頭記号を移す更新も、すべての式が同じ旧 config を参照します。
受理用・出力用で式を共有し、参照実行・通常実行・stream・同段階の正規化へ接続できます。
値の不変性と保持領域は共通層、語の走査と更新は拡張側が計上します。
構造化値から区間や有限性を推測せず、scalar native 命令への変換は提供しません。

`cost_output` は別の重み型 `Cost` と min-plus 観測を持つ出力付き機械です。
`execution().plan(ir)` で実行し、`coalesce(ir)` で同一入力・接続先・出力の辺をまとめます。
自然数の辺集約と同じ `Semiring.coalesce()` を使いますが、代替経路は最小費用、経路の連接は費用の和です。
`eliminate_epsilon(ir)` は非巡回な入力 ε 部分を、自然数モデルと共通の `machine.paths` で除去します。
参照実行は経路を直接列挙し、閉路はこの有限和の手続きの対象外として拒否します。
拒否は結果なし、費用 0 の空出力は明示した結果として保持します。native lowering は提供しません。
`install_output_checkers(checkers)` は有限な ε-free support 上の Functional と Unambiguous を登録します。
可変長出力・終端出力・循環を含む paired-run グラフを自然数モデルと共有し、二つの性質を独立に検査します。
重みから経路の support を得る代数法則も検査します。

provider は runtime と合成計画を作る前に登録します。通常は `weighted_configs.install(planner)` を一度呼び、
同じ Planner と Checkers から作った runtime を `WeightedTransducer(..., runtime=runtime)` に渡します。
合成 kernel も `planner.kernels` の候補から選び、各因子の前提は共有 Checkers で検査します。
provider は完全な schema を持ち、例では制御位置と異なる modular counter の config 型を宣言します。
合成は各因子の config 型を保持し、列挙による有限表への変換だけが表の制御位置へ写します。
通常の `.compose()` で登録を引き継ぎ、provider の必要な後続・終端だけを native frontier へ渡します。
問い合わせ用と列挙用で異なる provider を登録した場合も、合成は両方を保持します。
列挙能力は任意です。`planner.providers.register(STAGE, WEIGHTED_CONFIGS, CONFIGS)` だけを登録すれば、
問い合わせと合成は使えますが、その外部 provider に全実体化を要求すると拒否します。
束縛済みの候補列は不変で、後からの登録で既存の実行候補や合成計画を書き換えることはありません。
