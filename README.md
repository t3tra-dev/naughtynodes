# naughtynodes

状態遷移系の構築・解析・変換・実行を扱うコンパイラ基盤です。
有限 Boolean acceptor、出力付き transducer、型付き config、自然数重み付き出力、
maximal-munch lexer、global rank による書き換えを、それぞれの観測契約で扱います。
合成・最適化・lowering は遅延計画となり、結果を要求したときに評価します。
表層 API に評価方式の切り替えはありません。

単独実行できる利用例は [サンプル一覧](examples/README.md)、拡張の実装は
[Python 拡張](examples/extension/README.md) と [独立 native 拡張](examples/native_extension/README.md) を参照してください。
現行の API・適用範囲はこの README に記載しています。

## インストールと対応環境

PyPI への初回公開後は、次のコマンドで利用できます。

```sh
uv add naughtynodes
# pip の環境では: python -m pip install naughtynodes
```

通常の GIL 付き CPython 3.12〜3.15、Linux (x86_64 / aarch64、glibc 2.28 以上または musl 1.2 以上) 、
macOS (Intel / Apple Silicon、wheel は 11.0 以上) 、Windows x64 を配布対象とします。
Python 自体の最低 OS 要件も満たす必要があります。
wheel には native 拡張と型情報を同梱し、利用時に C++ コンパイラは不要です。
sdist からのビルドには C++20 対応コンパイラが必要です。
API・保存形式は試作段階のため、利用側で版を固定してください。

ライセンスは [MIT](LICENSE) です。native 拡張に含まれる依存の通知は
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) に記載しています。
対応範囲、GitHub Actions / Trusted Publishing の初期設定、リリース手順は
[RELEASING.md](RELEASING.md) を参照してください。

## 開発環境

Python 3.12 以上、uv、C++20 対応コンパイラを使います。
CMake、Ninja、nanobind、scikit-build-core、検査ツールは `dev` グループに含まれます。

```sh
uv sync --locked --no-install-project
uv sync --locked --no-build-isolation-package naughtynodes
uv pip install --no-deps --no-build-isolation -e examples/native_extension
```

先にビルド依存を `.venv` に配置することで、clangd が参照するヘッダパスを同じ環境に保ちます。
Python の編集は editable install に反映されます。native・binding・CMake の変更、
Python モジュールの追加・移動・削除には再ビルドを使います。

```sh
uv sync --locked --no-build-isolation-package naughtynodes --reinstall-package naughtynodes
```

CMake は `CMAKE_EXPORT_COMPILE_COMMANDS` を有効にしています。
`.clangd` は `build/editable/compile_commands.json` を参照します。
nanobind の stub generation が `build/editable/stubs/naughtynodes/_native.pyi` を生成し、
wheel にスタブと `py.typed` を同梱します。strict Pyright もこの生成物を使用します。

## 端末での可視化

```sh
naughtynodes show my_package.machines:recognizer
uv run --no-sync naughtynodes show examples.showcase:acceptor
uv run --no-sync naughtynodes show examples.showcase:transducer
```

`module:machine` は、import 可能な Python モジュールと、その中に置いたモデルの属性名です。
カレントディレクトリも検索します。モジュールは通常の Python import として実行し、取得した関数を自動では呼びません。
`python -m naughtynodes show ...` も同じ入口です。

状態は間隔を揃えた複数行の格子に配置し、接続関係に応じて順序を調整します。
線を引いた後に余分な直線部分と空白を詰め、枠・矢印・ラベル・交差を見分ける余白を残します。
Unicode の罫線で初期状態・受理状態を描き、枠を避ける直交線と遷移 ID で結びます。
自己ループ・逆向き・並列の遷移には別の経路を割り当て、交差では縦線を切って横線を通します。
交差は接続点ではありません。遷移一覧で接続先・入力・出力を確認できます。
ε は空語、`'ε'` はその文字の入力を表します。transducer の終端出力は遷移出力とは別に表示し、
拒否と空出力を区別します。自然数重み付きの出力も表示できます。
罫線は [Ratatui の border symbols](https://docs.rs/ratatui/latest/ratatui/symbols/border/index.html) のような
単線・二重線・丸角の組み合わせです。外部の描画ライブラリは使いません。

受理機械では同じ登録環境の `minimize` を実行し、図が変わる場合だけ `Original` の右隣に
`Minimized` を枠付きで並べます。必要な決定化も Planner が準備します。
到達可能な決定的な図では、状態番号と辺の列挙順だけの変更は比較図を増やしません。
最小化が未対応・前提未成立・予算不足なら理由を示し、元の図を残します。
現在の最小化は Boolean の受理機械が対象で、出力付き transducer には受理言語の最小化を適用しません。
性質一覧は引き続き元のモデルに対する検査結果です。

端末では枠・受理状態・矢印・性質の記号を色分けし、見出しを太字にします。
`--color auto` が既定で、パイプ・リダイレクト・`TERM=dumb`・`NO_COLOR` では装飾を抑制します。
`--color always`／`--color never` で明示的に指定できます。

図と性質一覧が端末の幅・高さを超えると、POSIX 端末では **← → ↑ ↓** で表示ページを移動します。
`q`／Esc で終了し、Ctrl-C でも端末設定を復元します。リサイズにも追随します。
`--no-pager`、パイプ、リダイレクトでは全体を標準出力へ書き、キー入力を待ちません。
日本語の全角文字や結合文字を考慮して表示領域を切り出します。
ANSI 装飾は文字幅に含めず、ページの左右端では装飾を復元・解除します。

性質は元のモデルの Checker 登録で調べ、先頭の凡例に `✓ Proven`／`✗ Refuted`／`? Unknown` を示します。
各行は `✓ finite-alphabet [all]` の形式で、検査範囲は `all`／`reachable` を併記します。
標準の性質に加えて、モデル宣言や保持した証拠にある性質も対象です。表示できること自体を証拠とは扱いません。
有限表・有限な到達部分を列挙できる表現が対象です。必要な準備変換を使った場合は図に明記し、
検査結果は元のモデルのものを表示します。復号手続きのない記号は `#番号` で表示します。
無限な構成の列挙や大きすぎる図は予算で停止します。`--max-states`、`--max-operations`、`--max-bytes` で
検査・列挙・描画の予算を変更できます。予算不足を無限性の証拠とは扱いません。

外部の表現は `visualization.DIAGRAM` に `DiagramSource` を提供できます。
`runtime.planner.providers.register(stage, DIAGRAM, provider)` で既存の登録環境に追加し、
読み取り時に `Evaluation` を受け取って有限な `Diagram` を返します。これは表示用データであり、新しい IR ではありません。

## 受理・変換・コンパイル

```python
from naughtynodes import automata, compiler
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import LanguageBuilder
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import accepts as encoded_accepts
from naughtynodes.machine import MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Deterministic, Proven, check
from naughtynodes.targets.regexp import ECMAScriptRegex

alphabet = FiniteSymbols(("0", "1"))
with LanguageBuilder(input_domain=alphabet) as b:
    zero, one = b.symbol("0"), b.symbol("1")
    language = b.finish(b.concat(b.star(b.union(zero, one)), b.concat(zero, one)))

machine = ExistentialAcceptor(alphabet, compiler.lower(language, to=MachineIR))
dfa = automata.determinize(machine)
minimal = automata.minimize(dfa)
assert minimal.accepts(("1", "0", "1"))
assert not minimal.accepts(("1", "0"))
assert isinstance(check(minimal, Deterministic), Proven)
assert isinstance(automata.equivalent(machine, minimal), automata.Equivalent)

encoded = compiler.lower(minimal, to=EncodedIR)
assert encoded_accepts(encoded, (1, 0, 1))
pattern = compiler.compile(minimal, target=ECMAScriptRegex())
# JavaScript: new RegExp(pattern).test("101") === true  (flags なし)
```

`compiler.lower(..., evaluation=request)` または `budget=ResourceBudget(...)` で計画探索にも予算を適用できます。
返る IR は遅延のままです。同じ `Evaluation` で実体化すれば、探索から変換本体までの消費量をまとめて管理できます。
この入口でも準備変換を探索し、例えば交替機械は義務集合の NFA 展開を経て Encoded へ接続します。
適用前提は変換本体の前に、確立する性質と提供能力は実行後に、呼び出し側の `Checkers` で検査します。
検査を通るまで結果をキャッシュせず、後続へ渡しません。
同じ宣言を持つ同順位の候補も遅延のまま保持し、実行時の検査を通った候補から選びます。
同順位で複数の経路が検証に成功した場合は曖昧性を報告します。

言語式の原子は空言語、空語、記号、和、連接、反復です。
Machine の有限遷移表は `ExistentialAcceptor.builder()` でも直接構築できます。
ε-NFA の決定化と partial DFA の最小化は同じ Machine 段階の変換です。
最小化は実行時に決定性の証拠を要求します。
目的は、同じ受理言語を表す partial DFA の状態数を最小にすることです。完全性は保存しません。
有限記号表では、Hopcroft 法・単項アルファベットの周期解析・非巡回グラフの後向き統合を C++ で実行します。
適用条件を満たす候補の中から費用を推定して選ぶため、呼び出し側にアルゴリズムの指定は不要です。
準備したグラフを候補間で共有し、準備から結果の構築まで同じ Evaluation に計上します。
外部の述語表現には、列挙・分割・builder の能力を使う共有実装を適用できます。
モデルの性質は宣言を合成して表します。組み込みの宣言は次の形です。

```python
class FiniteAcceptor[S: Hashable](ExistentialAcceptor[S], requires=(FiniteConfigurations,)):
    ...

class DFA[S: Hashable](FiniteAcceptor[S], requires=(Deterministic, EpsilonFree)):
    ...

class CompleteDFA[S: Hashable](DFA[S], requires=(Complete,)):
    ...

NFA = FiniteAcceptor
```

`recognizer` と `acceptor` は一般には同義に近い用語です。この API では `Existential` によって
「入力語全体を消費する有限の受理実行が少なくとも一つ存在する」という受理方式への限定を表します。
`ExistentialAcceptor` は ε 遷移を許し、config・入力領域の有限性や列挙能力は仮定しません。
分岐方式を限定しない有限語の Boolean 観測には `LanguageRecognizer` を使います。
交替機械は `LanguageRecognizer` で構築し、NFA 化によって存在的受理へ変換した後に `ExistentialAcceptor` へ接続します。
どちらのモデル名も、全入力で問い合わせが停止して受理／拒否を返す decision procedure を保証しません。
`bool` という戻り値型も停止性の証拠ではなく、未対応や資源不足は拒否の `False` と区別します。

`FiniteConfigurations` は既定で **全ての完全な config** の有限性です。`FiniteControl` や到達部分の有限性とは区別します。
`FiniteAcceptor` とその別名 `NFA` は、この有限性を持つ存在的受理機械です。認識する言語の有限性は要求しません。
本 API の `NFA`・`DFA` は **入力領域を一般化した有限 config 機械** を指します。
有限アルファベットを要求せず、無限入力領域も許します。`NFA` は ε 遷移と決定的な機械の両方を許します。
`DFA` は決定的かつ ε-free ですが、遷移が欠けた入力を拒否する partial DFA です。
`CompleteDFA` は入力領域全体に対する遷移の存在も要求しますが、入力領域の有限性は追加しません。
教科書的な「有限アルファベット・全域の遷移関数」を要求するモデルは、`CompleteDFA` に `FiniteAlphabet` を追加して宣言します。
`check()` や `view()` が入力領域を有限化したり、欠けた遷移を補ったりすることはありません。

```python
from naughtynodes.foundation import Evaluation
from naughtynodes.models import DFA, NFA

request = Evaluation()
report = DFA[str].check(minimal, evaluation=request)
view = report.require()  # 宣言した要求がすべて成立した場合だけ証拠を束縛する。
nfa = NFA[str].view(view, evaluation=request)  # 証拠と同じ IR を引き継ぐ。
assert DFA.refines(NFA) and issubclass(DFA, NFA)
```

`refines()` と `issubclass()` は宣言の原子を比較し、別々に宣言したクラスでも要求集合が同じなら同等です。
比較だけでは解析しません。`view()` は対象・観測・scope・parameters の合う証拠を要求し、欠けた証拠を自動生成しません。
`check()` はモデルの `requires` を検査し、`report.outcomes` に要求ごとの `Proven`／`Refuted`／`Unknown` を保持します。
入力の runtime に登録した Checker を使い、`checkers=` で独立した登録環境も指定できます。
検査は決定化や不要状態の除去を暗黙に行いません。`require()` は未成立なら PreconditionError、資源不足なら
ResourceLimit を伝播します。既存の証拠には `view(source, proofs=...)` をそのまま使えます。
`DFA.builder()` による証拠なしの構築は行わず、`ExistentialAcceptor.builder()` → `DFA.check().require()` の順に進めます。
Pyright で具体的な戻り値型を保つ場合は `DFA[str].check(...)` のように記号型を指定します。
実行時の原子比較は Python の MRO や静的な継承関係を変更せず、他クラスのメソッドも追加しません。
`EpsilonFree` は入力 ε 辺の不在だけを表し、決定性や空入力の拒否を要求しません。
`class EpsilonFreeNFA[S: Hashable](FiniteAcceptor[S], requires=(EpsilonFree,)): ...` という宣言も利用できます。
全 config と到達部分の要求は区別し、`EpsilonFree.within(Scope.REACHABLE)` の証拠を全 config へ流用しません。
有限 Boolean acceptor の保持済みの決定性証拠は、同じ scope の有限性と合わせて ε-free の証拠へ導出できます。
`Acyclic` は ε 辺を含む完全な config の遷移グラフに閉路がないことを表します。
`Accessible` は初期 config から到達不能な control location がないこと、`Coaccessible` は
有限の継続で終状態へ到達できない control location がないことを表します。
標準の後二者の検査は control と config が一対一の有限 Boolean 表・区間述語表に対応し、
任意の config 列挙や制御位置への射影からは証明しません。
`class UsefulDAG[S: Hashable](FiniteAcceptor[S], requires=(Acyclic, Accessible, Coaccessible)): ...`
も同じ宣言・検査・view の仕組みを使います。
Planner は到達不能状態・終状態へ到達できない状態を除く準備変換を選択し、結果の性質を検査できます。
空言語は初期状態を持つ `Coaccessible` な有限表へ変換できないため、その要求は不成立になります。
受理言語の保存だけではグラフの性質は移送せず、CSR lowering は配置の対応を検査して証拠を移します。
動作する例は [graph_properties.py](examples/graph_properties.py) を参照してください。
`FiniteAlphabet` は宣言された入力領域全体の有限性です。記号の列挙手続き、表に現れる記号数、
provider が対応する入力の部分集合とは区別します。上下限を持つ整数領域も、全記号を列挙せず検査できます。
`Terminating` は各有限入力に対するすべての遷移実行が有限であることを表します。
入力を消費する閉路を許し、有限グラフでは到達可能な ε 閉路を反例にできます。
Boolean interpreter の重複除去や kernel の停止とは別の主張です。実時間スタックも有限 config を仮定せず検査できます。

語出力のモデルも同じ宣言・証拠束縛を使います。
`FunctionalWordTransducer` は有限入力語から有限出力語への部分関数を観測します。
拒否は `None`、定義された空出力は `()` であり、一入力に対する複数の出力語を返す関係は表しません。
config の有限性や現在の表現の決定性は名前から仮定せず、標準 builder が作る有限 subsequential 表と区別します。
語関数という観測の宣言だけで `Functional` の Evidence を発行することはなく、検査済みの証拠は別途束縛します。

```python
class FunctionalWords[I: Hashable, O: Hashable](FunctionalWordTransducer[I, O], requires=(Functional,)):
    ...

class SequentialWords[I: Hashable, O: Hashable](FunctionalWords[I, O], requires=(Sequential,)):
    ...

class UniquePaths[I: Hashable, O: Hashable](WeightedTransducer[I, O], requires=(Unambiguous,)):
    ...
```

`Sequential` は、終端出力を許す有限の決定的 transducer (subsequential 形式) で語関数を実現できるという性質です。
この API では終端出力を許す用語法を採用します。これは語関数の実現可能性であり、現在の表現の分類名ではありません。
現在の表現の決定性や経路の一意性は意味しません。同一出力の重複経路をまとめられる場合は成立し、
より一般の構成が必要な場合は `Unknown` です。重みの観測を捨ててこの性質を付けることはありません。
`Functional` は入力ごとの出力語が高々一つ、`Unambiguous` は受理経路が高々一つであることを検査します。
`FunctionalWordTransducer`・`WeightedTransducer` の `view()` は入出力領域・IR・runtime を保ち、合成・問い合わせへ証拠を引き継ぎます。
動作する例は [semantic_properties.py](examples/semantic_properties.py) を参照してください。
Compiler・Execution・等価性検査は view の証拠を要求へ引き継ぎます。
最小化・決定化・product・明示的な lowering は入力の証拠を遅延計画に保持し、実行時の前提検査に使います。
独自の表層操作も `checkers.bind_inputs(result, *views)` で、その Call の入力証拠を保持できます。
保持した証拠を直接使う場合は
`checkers.adopt(machine, evidence, evaluation)` で採用でき、解析キャッシュの寿命には依存しません。
信頼された保存変換が移送した証拠は、完成した snapshot の寿命に結び付きます。
変換契約の `preserves` は保存する性質、`unchanged` は保存する部品を宣言します。
依存先がすべて `unchanged` に含まれる性質だけを依存情報から再利用し、`effects` にない部品の不変性は推論しません。
変換済みの計画を別の要求で再利用しても失われず、独立した Checkers からも正確な対象・観測・scope で参照できます。
有界な config program の決定化も同じ入口を使い、受理言語を保存して有限な config 表現へ変換します。
有限集合と区間述語の共通アルゴリズムは、述語の分割能力を利用します。
ε-free Boolean product は `BooleanSource` の後続と guard の積を使い、
問い合わせで必要な config の後続だけを構築します。有限列挙の `BooleanEnumeration` と
結果を構築する `BooleanBuilder` は別の能力です。決定化・最小化は両者を要求し、
product の実行は cursor だけでも接続できます。native の遅延 product も候補として使えます。
合成全体の有限化は因子の有限性を要求せず、予算内で到達探索を完了した場合にだけ表を公開します。
全資源が無制限の要求では、探索に追加 100,000 operations の枠を使います。より大きな探索には明示的な予算を渡します。
探索の打ち切りでは部分表や有限性の証拠を返さず、費用を計上して資源超過を報告します。
有限記号の native view と述語 view は `BooleanCursor` を介して組み合わせられます。
共有の等価性検査もこの cursor を使い、ε-free の合成を全実体化せずに必要な状態対を探索します。
RegExp のように有限表を要求する消費側には、Planner が同じ Machine 段階の実体化を挿入します。
product の決定性・有限性は同じ scope の入力の証拠から導出し、論理上の全直積の走査を省けます。
`automata.product()` は有界な `CounterMachine`・`RegisterMachine` も受け取り、
有限性を検査して有限表へ展開する準備を遅延計画へ組み込みます。

Encoded の操作は内部表現の入力を受け取ります。通常の facade は元の記号を受け取り、
共通の Execution を通して表現・前提条件・kernel を選びます。
RegExp backend は一つの Unicode scalar を表す文字列記号に対応し、
`mode="fullmatch"` または `mode="search"` の Boolean 観測を保存します。capture は生成しません。

## config と値の出力

`ConfigProgram` は型付きフィールド・純粋な式・guard・入力消費・同時更新を保持します。
構造化値も `ValueEncoding` を `builder(values=(...))` で束縛して同じ式・更新へ接続できます。
値域の `validate` と同一性を決める `key` を指定します。同じキーの値は guard・更新・観測で置換可能とする契約です。
探索はこのキーを使い、値オブジェクトの Python 上の等価性や hash 可能性には依存しません。
外部例 `nn_demo.stack_fields` は二つのスタック間で先頭記号を移し、受理判定・出力・stream で使えます。
値は不変性・値域・資源量を検査します。scalar 専用の解析や native lowering は別の能力です。
Boolean 受理と語の出力は、それぞれの relation がこの program に付ける観測です。
更新と遷移出力はすべて旧 config を読み、終端出力は入力処理後の config を読みます。

```python
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.machine.config import ConfigField
from naughtynodes.models import RegisterTransducer

symbols = FiniteSymbols(("a", "b"))
last = ConfigField("last", symbols.type)
with RegisterTransducer.builder(input_domain=symbols, fields=(last,)) as b:
    q = b.state()
    b.set_initial(q, values=("a",))
    b.set_final(q, output=b.emit(b.field(last)))
    current = b.input_value(at_end="a")
    b.transition(
        source=q,
        target=q,
        guard=b.boolean(True),
        updates={"last": current},
        output=b.emit(b.field(last)),
    )
    delayed = b.finish(accept=b.boolean(True))

assert delayed.transduce(("b", "a")) == ("a", "b", "a")
assert delayed.reference_transduce(("b", "a")) == ("a", "b", "a")
assert delayed.transduce(()) == ("a",)

finite = delayed.to_transducer()  # 同段階の遅延変換。有限到達性は実行時に検査する。
assert finite.transduce(("b", "a")) == ("a", "b", "a")
```

語型の値は `empty_word`・`singleton`・`concat` で組み立て、フィールドへの保存と出力に共有できます。
`emit(...)` は scalar と語の式を受け取り、一つの語の式へまとめます。例えば入力を逆順に蓄積して終端で出力できます。

```python
from naughtynodes.algebra.output_monoids import Word, word_type

buffer = ConfigField("buffer", word_type(symbols.type))
with RegisterTransducer.builder(input_domain=symbols, fields=(buffer,)) as b:
    q = b.state()
    b.set_initial(q, values=(Word(symbols.type, ()),))
    held = b.field(buffer)
    current = b.singleton(b.input_value(at_end="a"))
    b.transition(source=q, target=q, guard=b.boolean(True), updates={"buffer": b.concat(current, held)})
    b.set_final(q, output=b.emit(held))
    reverse = b.finish(accept=b.boolean(True))

assert reverse.transduce(("a", "a", "b")) == ("b", "a", "a")
stream = reverse.stream()
stream.feed(("a",))
stream.feed(("a", "b"))
assert stream.finish() == ("b", "a", "a")
```

語の表現契約は記号の `ScalarEncoding` に合わせて自動で束縛します。
scalar 式からなる語の構築は既存の native 出力表へ lower できます。
動的な語型フィールドは参照実行・継続実行・合成で扱えますが、scalar native lowering の対象には含めません。

`RegisterMachine` は同じフィールド・式を Boolean 受理に使い、`CounterMachine` は自然数フィールド一つの API です。
語型フィールドも、必要な式が全域で更新が値域を守る場合は `automata.product()` で有限 acceptor や
他の config program と合成できます。標準のこの接続は有限入力・ε-free・EXISTENTIAL／PRIORITY を対象とします。
問い合わせには必要な config だけを生成し、有限表が必要な操作では合成全体の到達閉包を別途検査します。
`fields=()`、初期値 `values=()`、更新 `updates={}` も使えます。制御位置だけを config に持ち、
guard・入力読み取り・出力式を使う program を、同じ解析・簡約・native lowering へ接続できます。
`IntegerSymbols` は整数値を列挙せず入力・出力に使えます。
意味型と実行時の値表現は `ScalarEncoding` で結び付け、文字列記号を整数番号で保持できます。
`interpretation=DefinitionKey(...)` は番号の解釈を宣言します。標準の番号・値には `CANONICAL_SCALAR` を使い、
同じ domain に別の番号付けを使う codec は別の識別子を持ちます。上下限が同じことだけでは接続しません。
`ConfigRule` は構築スキーマに、独立して任意の参照評価・抽象評価・同段階の正規化を接続します。
宣言だけでも構築でき、必要な実装がない操作は利用時に未対応と診断します。
例えば外部の `double(x)` は加算へ展開でき、native 命令を増やさず実行できます。
正規化規則のない拡張式も、参照評価があれば有限入力を含む標準の実行候補になります。
純粋な式も部分関数になり得るため、要求された根だけを評価します。定数畳み込みには `total=True` も必要です。
拡張式や語変換 provider は、意味上の未定義を `foundation.diagnostics.Undefined` で報告します。
診断コードは独自に指定でき、通常の実装例外や `ContractError`、`ResourceLimit` とは区別されます。
存在判定は「拒否 < 未定義 < 受理」で経路を集約します。受理経路があれば成功し、なければ保留した
式・フィールド値域の診断を返します。優先順位付き選択の失敗、実装契約違反、資源不足はその場で伝播します。
入力と出力は別の値域を選べます。`output_domain=labels` を builder に渡し、
`b.value(labels, "label")` で出力用の定数を作ります。保存フィールドにも別の domain を束縛できます。

`config_opt.simplify()` と `normalize()` は受理・出力の program に共通です。
Machine の式から native の `ScalarProgram` への変換は専用 adapter が担当します。
受理の探索と語を生成する実行は独立した native table が担当します。
区間不変条件や保存量の解析、独立検証器に渡す Certificate、有限到達部分の展開も提供します。
優先順位付き選択では、先行規則が選ばれない範囲に後続規則を絞り、不変条件を推論・検証します。
有限性の証拠から列挙手続きの存在を推測することはありません。
上下限が無限でも、不変条件を `verify_invariant()` で検査し、`config_opt.simplify_reachable()` に渡せます。
例えば一方のフィールドが増え続けても、もう一方が常に 0 ならその比較 guard を簡約できます。

`automata.compose()` は config を持つ語変換も直接合成します。入出力を列挙した有限表は必要ありません。
表層は入出力 domain と runtime を渡し、Machine 層の `operations.compose()` が native／step の表現を選びます。
各計画の config 型は構築時に確定し、kernel と前提は評価時に検査します。
config program と有限表の因子は個別に Encoded へ lower でき、native の step 実行を同じ順序で接続します。
外部の因子も、同じ Planner に登録した lowering と Encoded の WordSource 能力で接続できます。
Machine と Encoded の provider は、各段階の `WORD_STEPS` に対して `planner.providers.register()` で登録します。
同じ Planner を使う実行・合成・lowering がその登録を参照し、facade ごとの能力指定は不要です。
因子の値表現を変える経路には、それを処理する明示的な step adapter が必要です。
`encoded.lowering.reindex_transducer` の `STEP_CONTRACT` と `lower_steps` を通常の Planner に登録すると、
記号番号を変える有限表を同じ合成へ接続できます。入力と出力の対応は独立に検査します。
因子の有限化で config 型が変わっても、入出力の観測と値表現を保存していれば接続できます。
合成の型・定義・配置は共有 DAG を保持します。同じ計画の自己合成でも定義を複製せず、
実行時に各出現の独立した config を予算内で開きます。
要求ごとの config を保持し、上流の終端出力を下流へ渡します。下流の拒否後は処理を止めます。
複数記号の中間出力も、一記号ずつ最後の因子まで伝えてから続きを処理します。
通常出力と終端出力に同じ順序を使い、拒否後の不要な更新や終端計算を実行しません。
native の一括実行は定義と入力語をキーに結果を共有します。通常の問い合わせは、この一括実行と
一入力ずつ進める実行を費用から選びます。共有の多い恒等合成と、後段で早く拒否される合成の違いを扱い、
入力被覆率による推定と選択理由を診断へ残します。推定から適合性や拒否を確定することはありません。
有限表を必要とする解析・lowering には、`RegisterTransducer.to_transducer()` が拒否・空出力・終端出力を保って
有限到達部分を展開します。標準 Planner もこの準備変換を使います。

```python
from naughtynodes import automata
from naughtynodes.foundation.semantics import Pending

pipeline = automata.compose(delayed, delayed)
assert pipeline.transduce(("b",)) == ("a", "a", "b")
stream = pipeline.stream()
assert isinstance(stream.feed(("b",)), Pending)
assert stream.finish() == ("a", "a", "b")
```

語関数の `stream()` は終端成功まで出力を保持します。`Pending` は未確定、`None` は拒否、`()` は受理した空語です。
全体の拒否・失敗が確定した場合は未確定出力を破棄し、session を閉じます。
合成の下流だけが拒否・未定義になっても、上流の語全体の結果が必要なら評価を続けます。

## 出力、重み、順序

| API                        | 観測                                                                            |
| -------------------------- | ------------------------------------------------------------------------------- |
| `FunctionalWordTransducer` | 出力語または拒否。空出力・終端出力も保持                                        |
| `WeightedTransducer`       | 出力語ごとの自然数重み。`dict[Word[O], int]` を返し、合成で同じ語への寄与を加算 |
| `Lexer`                    | 最長一致・同長時の規則順位による token と失敗位置                               |
| `RankedRewriter`           | 全体の merge priority と同順位時の左側優先による書き換え結果                    |

重みの辞書キーは記号領域に束縛された `Word` です。`FreeMonoid(output_domain).word(symbols)` でキーを作り、
`word.symbols` で表示用の記号 tuple を取得できます。Python では等しい `True` と `1` も別の記号として保持します。

重み付き合成は必要な config の後続と終端結果を問い合わせられます。
`WeightedComposition` は有限表と外部 provider を接続し、因子と証拠の由来を直接の子による共有 DAG として保持します。
費用推定も一意な定義と出現回数から行います。出現ごとの config が必要な実行や配置は、要求の予算内で展開します。
provider、native view、実体化した表の候補を、費用・問い合わせ回数・既存配置から選択します。
問い合わせ能力と全体の列挙能力は別に登録します。複数の終端出力を保持し、
入力 ε は非巡回な ε 部分を有限和で除去できる範囲で扱います。

lexer の規則には正規言語を指定できます。

```python
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import LanguageBuilder
from naughtynodes.models import Lexer
from naughtynodes.semantics.lexical import Token

symbols = FiniteSymbols(tuple("0123456789 "))
with LanguageBuilder(input_domain=symbols) as b:
    digit = b.empty()
    for c in "0123456789":
        digit = b.union(digit, b.symbol(c))
    number = b.finish(b.concat(digit, b.star(digit)))
with Lexer.builder(input_domain=symbols) as b:
    b.rule("integer", number)
    b.rule("space", (" ",), skip=True)
    lexer = b.finish()

stream = lexer.stream()
assert stream.feed("12").tokens == ()
assert stream.feed("3 ").tokens == (Token("integer", 0, 3),)
assert stream.finish().tokens == ()
```

`feed()` は一時的な入力切れ、`finish()` は真の入力終端です。
位置は全 chunk を通した絶対位置で、未確定入力と対応情報を session が保持します。
開始・chunk・継続状態の契約に加え、token が受信済み入力と新しく確定した範囲に収まることを検査します。
公開 token 種別は `lexer.ir.kinds` に束縛され、未定義の名前や skip 規則名を返す kernel・observer は拒否します。
token 名を変える対応は、対応先の種別 domain を宣言します。
範囲外や重複公開、違反や資源不足では session を閉じます。
長さの変わる入力変換を含む経路でも、問い合わせごとの provenance から元入力の位置へ復元します。

`Lexer.builder(runtime=...)` の言語規則も、host の Planner・Checkers で準備します。
独自の Algebraic Op や Machine 表現の規則を使う場合は、その言語用経路を同じ Planner に登録します。

名前付き capture の全体一致には `CaptureMatcher` を使います。次は `(a+)(b+)` の決定的な構築です。

```python
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.models import CaptureMatcher
from naughtynodes.semantics.captures import CaptureMatch, Span

symbols = FiniteSymbols(tuple("ab"))
with CaptureMatcher.builder(input_domain=symbols, groups=("left", "right")) as b:
    start, left, right = b.state(), b.state(), b.state()
    b.set_initial(start)
    b.transition(source=start, target=left, input="a", marks=(b.begin("left"),))
    b.transition(source=left, target=left, input="a")
    b.transition(source=left, target=right, input="b", marks=(b.end("left"), b.begin("right")))
    b.transition(source=right, target=right, input="b")
    b.set_final(right, marks=(b.end("right"),))
    matcher = b.finish()

assert matcher.match("aabbb") == CaptureMatch(
    Span(0, 5), (("left", Span(0, 2)), ("right", Span(2, 5)))
)
assert matcher.match("aba") is None
```

マークは消費前の入力位置を記録し、終端では入力長を記録します。
各 group は一経路で一度だけ開閉します。未参加は `None`、空 capture は `Span(p, p)` です。
構築検査・語変換への lowering・native 実行・結果復元は遅延し、一つの Evaluation の予算を使います。
`reference_match()` は独立した参照実行、`CaptureMatch.remap()` は明示した境界対応による位置復元です。
部分文字列検索や曖昧な capture の選択、繰り返し capture は扱いません。

選択された token に capture を付ける場合は `Lexer.with_captures()` を使います。
最長一致・規則順位・skip は lexer が決め、該当する matcher を token ごとに実行します。

```python
from naughtynodes.models import Lexer

with Lexer.builder(input_domain=symbols) as b:
    b.rule("pair", ("ab", "aab"))
    lexer = b.finish().with_captures({"pair": matcher})

tokens = lexer.tokenize("aabab")
assert tokens == lexer.reference_tokenize("aabab")
assert tokens.tokens[1].capture == CaptureMatch(
    Span(3, 5), (("left", Span(3, 4)), ("right", Span(4, 5)))
)
```

`CapturedTokenization` は元入力上の絶対範囲と lexer の失敗位置を返します。
capture を指定しない規則の token は `capture=None` です。指定した matcher が選択済み token を拒否すると
`token-capture-rejected` となり、別の規則を選び直しません。未選択の matcher は評価しません。
一括問い合わせの adapter であり、lexer と matcher の実行登録を保持して同じ Evaluation を使います。
長さが変わる lexer の入力対応も、構築時の `runtime` に束縛します。
同じ lexer の `tokenize()` と `stream()` がその対応を使います。

capture を Encoded へ lower した成果物は、内部タグ列の解釈と group 名を含めて保存できます。

```python
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.serialization import dumps, loads
from naughtynodes.foundation import Evaluation
from naughtynodes.standard import capturing

artifact = Compiler().lower(matcher.ir, to=EncodedIR)
imported = loads(dumps(artifact))
assert capturing().plan(imported).run((0, 0, 1, 1, 1), Evaluation()) == matcher.match("aabbb")
```

`capturing()` の入力は成果物の domain 上の記号番号です。読込時に group の開閉と入力進行を再検査し、
拒否・空 capture・未参加 group を保持します。

## スタック・交替・無限語・閉包

これらのモデルも独立した relation を `MachineIR.from_relation()` で公開し、標準の
Execution・Checker・変換契約を使います。relation の構築では制御参照と domain を検査します。
異なる分岐や受理条件を、有限 Boolean 表の遷移として直接解釈しません。

| モデル           | 原子と問い合わせ                                                                                                | 変換・成立条件                                                                                                                                                            |
| ---------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| スタック         | `StackConfig(location, Word(...))` と `StackUpdate(pop, push)`。`StackRelation` を `ExistentialAcceptor` で実行 | 一遷移で一入力を消費。最終制御かつ空スタックで受理。`machine.stack.unfold(ir, max_depth=...)` は全到達更新の深さを検査し、成功した場合だけ有限表を公開                    |
| 有限語の交替     | `Branches` の外側は OR、各 `frozenset` は AND。`AlternatingRelation` を `LanguageRecognizer` で実行             | `machine.alternating.to_nfa(ir)` が同時に満たす義務の集合を展開。変換後は `ExistentialAcceptor` で扱える。標準 Planner にも登録され、有限表を必要とするアルゴリズムへ接続 |
| Büchi            | `BuchiRelation` と `BuchiMachine.accepts(UltimatelyPeriodic(prefix, period))`                                   | 受理集合を無限回訪れる経路を検査。period は非空。有限語の `ExistentialAcceptor` と異なる観測                                                                              |
| 有理数の経路重み | `RationalRelation` と `RationalMachine.weight(word)`                                                            | `KleeneStar` を介して ε 循環を集約。非収束・資源不足では結果を公開せず、それぞれの診断を返す                                                                              |

スタックの先頭が top です。pop の prefix が一致しない規則は不適用となり、更新は旧スタックから
新しい不変値を作ります。制御位置が有限でも、スタックを含む config の有限性は仮定しません。
`automata.product()` は有限 acceptor とスタック、または二つのスタックを遅延合成できます。
専用の `BooleanSource` adapter が要求ごとの完全な config に handle を割り当て、問い合わせに必要な後続を計算します。
これは全到達部分を列挙できる能力とは別であり、有限表を要求する処理には有限化が必要です。
交替式の空 OR は偽、空 AND は真です。AND の義務を後続の単純な OR に読み替えません。
無限語の問い合わせは周期語に限定した membership であり、任意の無限ストリームや ω 言語の等価性判定ではありません。
標準 Checker は、同じ snapshot の全 config が有限である証拠から、到達部分の有限性を導きます。
scope の逆方向や、有限制御から config の有限性への含意はありません。

```python
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.rational import Rational
from naughtynodes.machine.rational import RationalArc, RationalRelation, eliminate_epsilon
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import RationalMachine

symbols = FiniteSymbols[str](("a",))
relation = RationalRelation(
    symbols.type,
    initial=0,
    finals=(Rational(1),),
    rows=((
        RationalArc(None, 0, Rational(1, 2)),
        RationalArc(symbols.index("a"), 0, Rational(1, 3)),
    ),),
)
machine = RationalMachine(symbols, MachineIR.from_relation(relation))
assert machine.weight(()) == Rational(2)  # 1 + 1/2 + 1/4 + ...
assert machine.weight(("a",)) == Rational(4, 3)

closed = RationalMachine(symbols, eliminate_epsilon(machine.ir))
assert closed.weight(("a",)) == machine.weight(("a",))
```

共通の ε 閉包は空経路を一度だけ数え、積の順序を保持します。非負有理数では各 scalar star の
収束を厳密に検査します。全制御表の閉包を求めるため、到達しない非収束部分もこの候補では拒否します。
標準 kernel はこの条件を選択前に検査するため、到達部分に対応する別の登録候補を選べます。
準備した ε 除去済み経路表は解析結果として実行・変換で共有し、失敗までに使った資源も要求全体へ計上します。
出力語を生成する ε 循環はスカラー閉包では扱いません。非巡回な出力付き ε 除去は star を必要としません。
これらのモデルは Python 実行を持ち、有限表に変換できたものは native アルゴリズムを利用できます。

## 公開 API の使い分け

Python の型注釈は API の入出力を表し、domain・観測・Evidence はその意味と成立条件を表します。
例えば `MachineIR -> MachineIR` という注釈だけでは、受理言語・出力語・重みのどれを保存する変換かは決まりません。

| 目的               | 主なシグネチャ                                                                          | 利用者が指定すること                                                |
| ------------------ | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| 機械の構築         | `Model.builder(*, input_domain=..., ...)` → `builder.finish()`                          | domain、必要な出力・field・選択方式                                 |
| 意味上の問い合わせ | `accepts(word, ...)`、`transduce(word, ...)`、`tokenize(word, ...)`、`match(word, ...)` | 元の domain の記号列。必要なら `budget` または共有する `evaluation` |
| 合成・変換         | `automata.product(left, right)`、`compose(left, right)`、`determinize(source)`          | 対象のモデル。結果は遅延計画                                        |
| 性質の検査         | `check(source, property, ...)`                                                          | 性質と scope。結果は `Proven`／`Refuted`／`Unknown`                 |
| モデルの要求検査   | `Model.check(source, ...).require()`                                                    | 宣言済みの性質。すべて成立すれば証拠を束縛した同じ IR の view       |
| 表現の選択         | `compiler.lower(source, *, to=T, ...)`                                                  | 目的の IR 型                                                        |
| 成果物の生成       | `compiler.compile(source, *, target=backend, ...)`                                      | backend と観測 mode などの設定                                      |

これは共通の引数を省略した一覧です。構築時の `runtime` に拡張の登録・探索・実行設定を束縛し、
同じモデルの一括実行・継続実行・合成・変換へ引き継ぎます。
入力・出力の domain が異なる場合は明示します。同じ Python 型を持つ domain 同士も、自動で同一視しません。
有限語の表層問い合わせは `Iterable` を受け取り、iterator も一度だけ消費します。
`reference_*` と `check()` も `budget` または `evaluation` を受け取ります。
両方の指定は拒否し、共有された `Evaluation` には入力処理・解析・実行の費用をまとめて計上します。
拡張の問い合わせ入口も `Evaluation.request(budget, evaluation)` で同じ規則を使えます。
無限語の問い合わせは `UltimatelyPeriodic`、Encoded の kernel は符号列を受け取る契約を持ちます。

Boolean 受理の表層 `ExistentialAcceptor` は `InputDomain` を受け取り、記号の列挙や decode を要求しません。
外部の区間述語モデルも、domain・MachineIR・登録済みの runtime を渡して同じ `accepts()` と
`automata.determinize()`・`minimize()`・`product()`・`equivalent()` を使えます。
有限表を作る `ExistentialAcceptor.builder()` は `FiniteSymbols` を要求し、問い合わせの能力とは区別します。
受理・語出力・重み付き出力・有理数重み・lexer・capture・ranked rewrite は、共通の `WordQuery` で要求を受け渡します。
入力の符号化と表現検査を共有し、結果の意味や復元処理は各観測に置きます。
語出力と lexer の一括実行・継続実行も同じ束縛を使います。
ranked rewrite の結果は全域な出力語、有理数重みの結果は厳密な有理数です。部分的な語変換の拒否とは区別します。
`Execution` の入力・結果の表現宣言に従って、意味上の記号列をそのまま渡すか codec で変換するかを決めます。
codec の解釈も実行契約へ渡すため、同じ意味型でも番号付けが異なる場合は明示的な対応が必要です。

## 登録と実行要求

lowering の入出力型は、登録する関数の注釈を使います。
外部 counting モデルも、Checker 環境を束縛してから次の形で登録します。

```python
pipeline.planner.register(CONTRACT, partial(lower, checkers=pipeline.checkers), supports=supports)
```

この lowering は `EpsilonFree` を前提とします。拡張の `install(pipeline)` は既存の非巡回 ε 除去を
準備変換として登録し、必要な場合に Planner が選び、結果の性質を検証してから native 表へ lower します。
adapter を直接呼ぶ場合も前提を検査し、ε 辺が残る入力から成果物を公開しません。

同じ段階の条件を整える変換は、実行用の `Transformation` をそのまま登録できます。

```python
pipeline.planner.register_preparation(
    TRANSFORMATION,
    partial(pack, checkers=pipeline.checkers),
    establishes=(Deterministic, FiniteControl, FiniteConfigurations),
    provides=(DENSE_LOOKUP,),
)
```

`transform(source: S) -> S` の表現型は注釈から読み、契約と前提は `Transformation` から取得します。
この場合、`requires` の再指定は拒否します。確立する性質・能力は別途明示します。
`Transformation.run` は snapshot 上の実処理、`transform` は公開 IR の遅延計画を作る入口です。
snapshot パスを使わず handle 同士を組み合わせる変換は、
`register_preparation(CONTRACT, transform, requires=..., establishes=..., provides=...)` で契約を宣言します。
保存する性質、確立する性質、提供能力は独立した宣言です。宣言を共有しても各実行入口の検査は省略しません。
信頼の指定は host の `Passes.register(..., trusted=...)` と Checker 登録に属し、準備登録からは付与しません。
設定を束縛する場合も、注釈を失う lambda を挟む必要はありません。

```python
from functools import partial

from naughtynodes.encoded.lowering import from_machine
from naughtynodes.planning import Planner
from naughtynodes.properties import Checkers

checks = Checkers()
planner = Planner()
planner.register(
    from_machine.CONTRACT,
    partial(from_machine.lower, checkers=checks),
    supports=from_machine.supports,
)
```

通常の関数、bound method、注釈付き `__call__`、`partial` を登録できます。
関数の引数と戻り値には解決可能な具象クラスを指定します。未注釈・未解決の名前・Union などは登録時に拒否します。
文字列の注釈は定義元の名前空間で解決します。未束縛の必須設定も登録時に検出し、変換本体は実行しません。
backend は `lower(source: S, evaluation: Evaluation) -> T` と
`emit(target: T, evaluation: Evaluation) -> A` が型の宣言を兼ねます。
`analyze_support` との型の接続も計画前に検査します。
観測対応、前提、能力、定義 ID、信頼の宣言は型注釈とは独立して指定します。

Encoded へ lower する adapter は、変換本体を `EncodedIR.plan(source, CONTRACT, execute, schema=..., layout=...)`
へ渡せます。`execute(evaluation)` は検証済みの `Snapshot[EncodedBody]` を返します。
`EncodedIR.from_body(body, evaluation=evaluation)` で同じ要求を公開処理にも渡せます。
計画は完成した Context・Stage・schema・layout を検査し、通過した snapshot だけをキャッシュします。
準備依存は `preparations`、観測対応は `binding`、実行前の検証は `obligations` へ明示します。
各段階の公開条件と、段階を接続する adapter の意味保存契約は別々に維持します。

標準部品の構成は `standard.py` にまとめています。
`install_checkers(registry)` と `install_routes(planner, registry)` は拡張と同じ登録 API を使います。
Compiler と観測別の実行 factory は `standard.configure()` で登録環境を構成します。
明示した Planner はそのまま共有し、標準経路を再登録しません。必要な経路・Checker は host が構成します。
`runtime = host.runtime(transduction)` は host の Planner と Checkers を factory に渡して束縛します。
外部の factory も同じ入口を使え、返す Execution が別の Planner や Checkers を持つ場合は拒否します。
「host を作る → 部品を登録する → runtime を作る → モデルへ同じ runtime を渡す」の順で構成します。
語出力・重み付き出力の能力実装は `planner.providers.register(stage, interface, provider)` に登録します。
実行・合成・lowering は同じ登録を使い、Machine と Encoded、後続取得と有限列挙は別の能力として束縛します。
provider は runtime と計画を作る前に登録します。束縛済みの候補列は不変で、後からの登録では変更されません。
追加した provider を使う場合は、再び `host.runtime(factory)` で新しい runtime を作ります。
この入口は結果をキャッシュせず、毎回 factory を呼びます。標準 factory は新しい Execution を返すので、
モデル間では返されたインスタンスを共有します。異なる runtime を自動で合流することはありません。
例えば外部パッケージの installer 一つで provider を登録し、同じ host から問い合わせと成果物を作れます。
[weighted_composition.py](examples/weighted_composition.py) は、その登録・構築・合成・lowering を一つの実行例にまとめています。

標準の観測別 Execution に候補を追加し、その実行設定を facade に渡せます。
合成・変換・等価性検査の候補は `planner.kernels.register(kernels)` で登録します。
操作と Stage が一致する標準の登録束へ追加し、入力・結果の表現契約も照合します。
登録束はコピーして保持するため、登録後に元の束を変更しても host の候補は変わりません。
kernel や provider の登録は証明の信頼を付与しません。拡張候補を含む変換の結果の性質は、host の Checker で確立します。
合成・最適化も runtime を引き継ぎます。二項演算で異なる runtime が明示されていれば拒否します。
`runtime` を省略した場合も、標準の準備変換を使います。例えば交替機械の決定化では、
義務集合の NFA 展開を Planner が挿入するため、標準環境を明示し直す必要はありません。
`ExistentialAcceptor.transitions(handle, capability=...)` の後続列挙も明示的な能力で選択します。
handle は provider が定める完全な config の番号です。スタックの `step(config, label, evaluation)` は
別の契約です。Boolean 合成では専用 cursor の adapter を使い、直接の後続列挙には対応する provider が必要です。
config の解析を承認する場合は `acceptance(config_trust=...)`、`transduction(config_trust=...)`、
`Compiler(config_trust=...)`、または `install_checkers(registry, config_trust=...)` を使います。
指定する `ConfigTrust` は具体的な規則を保持し、その object identity に承認を束縛します。
同名や callback が等しい別実装へ承認を移しません。登録済みの承認集合と異なる明示設定は拒否し、
未指定の登録は既存設定を再利用します。
共通解析の provider は要求する性質・scope ごとに登録順で検査し、未判定・未対応なら次候補へ進みます。
解析 callback とキャッシュは登録ごとに分け、契約違反や資源不足は候補変更で隠しません。
変換は呼び出し元の Checkers を使い、解析器や信頼を暗黙に追加しません。
独立した registry で有限化・不変条件検証・ε 除去を行う場合は、必要な標準部品を先に登録します。

```python
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Checkers
from naughtynodes.standard import acceptance

pipeline = Compiler(checkers=Checkers())
runtime = pipeline.runtime(acceptance)
# runtime.planner.register(...)、runtime.register(...) で外部の候補を追加できる。
with ExistentialAcceptor.builder(input_domain=FiniteSymbols(("a",)), runtime=runtime) as b:
    q = b.state()
    b.set_initial(q)
    b.set_final(q)
    machine = b.finish()

request = Evaluation(ResourceBudget(max_operations=10_000, max_states=100))
assert machine.accepts((), evaluation=request)
assert request.usage.operations > 0
assert any(d.code == "selected-execution" for d in request.diagnostics)
```

`automata.determinize()`・`minimize()`・`product()` も、この runtime の Planner と Checkers を使います。
登録した準備変換は評価時に実行し、能力・前提を検査してから本体へ進みます。結果は同じ runtime を保持します。
有限記号の encode、guard、出力検査、成果物の domain 束縛は、型と値を区別する同じ所属判定を使います。
例えば `FiniteSymbols((1,))` は `True` を受け入れず、`FiniteSymbols((1, True))` は別々の記号として扱います。

共通入力の資源観測、投機的な候補準備、選択後の実行を区別します。
候補が増えただけで共通入力へ小さい予算を割り当てません。
登録した候補に準備上限を付ける場合も、打ち切りは不適合とせず保留し、他が成立しなければ残予算で再試行します。
試行・失敗で消費した資源は同じ要求に残ります。選択後の kernel の失敗はそのまま返します。
費用推定には要求全体で共有する小さな上限を設けています。`Execution.estimation_budget` で方針を指定でき、
上限に達した推定は Unknown として候補を残します。消費量と `estimation-cutoff` を診断に保持し、
この上限を準備や選択後の実行には適用しません。

Compiler も入口と最終 target の候補探索を交互に進めます。最終条件を検証した候補を保持し、
`Compiler(lookahead=32)` の追加探索回数を上限に比較します。検証済みの同順位候補は曖昧として拒否し、
打ち切りは `bounded-compilation` 診断に残します。未探索候補を含む大域的な最適性は保証しません。

探索・入力対応・式構築・native 実行・結果復元も Evaluation の予算を共有します。
遅延計画の入力・前提・内部準備は、不変な tuple として構築時に検査します。後から元のコンテナを変更して
前提検査を外したり、依存関係を差し替えたりすることはできません。
Op の属性制約は `constraint(attributes, evaluation)` として宣言し、検査内部の費用を同じ要求へ計上します。
`OpSchema` は constraint の実体まで照合し、同じ Region の定義を別 callback で置き換えることを拒否します。
書き換え時の制約検査も予算を共有し、資源不足では draft を破棄して元の Region を保持します。
語変換の出力生成と一括合成の実行キャッシュも計上し、予算超過時は途中までの消費量を残します。
語の継続実行では、受信済み chunk 全体の入力 domain を遷移の前に検査します。
早期拒否でも不正な suffix を通さず、chunk をまたぐ診断位置と検査途中の費用を保持します。
`Kernel.supports_argument(snapshot, argument, evaluation)` による適合性検査も対象です。
callback が入力走査・領域生成を計上し、不適合な候補に使った費用も要求に残します。
適合性の検査も priority 順に行い、実行可能な順位が決まれば下位候補を検査しません。
同順位の kernel は任意の `estimate(snapshot, argument, evaluation)` で `foundation.cost.CostEstimate` を返し、
推定 operations・bytes で比較できます。推定は小さな予算内で行い、打ち切りや未申告は Unknown として候補を残します。
前提検査を推定値で代用せず、推定後も同順位なら曖昧性を拒否します。
`Execution(meaning, planner, inputs=..., result=...)` には問い合わせの入出力表現の識別子を渡します。
`plan()`／`stream()` では問い合わせごとに具体的な `inputs`／`result` を束縛できます。登録や既定値は変更しません。
`Kernels(..., inputs=..., result=...)` は入力表現の識別子と、結果表現の検証契約を宣言します。
`InputCorrespondence(..., accepts=..., produces=...)` は入力変換の両端を、
結果の `Correspondence(..., accepts=..., result=...)` は受け取る表現と返す結果の契約を宣言します。
各対応と kernel の表現が問い合わせの宣言につながる候補だけを実行します。
整数の記号値と内部番号も、Python 型が同じという理由では接続しません。

観測を返す kernel と結果の対応には
`ResultContract` による値表現の検証を指定します。kernel の結果と各対応後の結果を、公開前に domain と照合します。
標準の Boolean、語、重み付き語、tokenization は専用の契約を持ち、外部表現も同じ入口を使えます。
値表現が snapshot に依存する kernel は、`inputs`／`result` に snapshot と Evaluation を受け取る factory を渡せます。
独自 scalar domain の語も、その配置が持つ ScalarEncoding を使って検査します。
語の表層 API は codec の解釈を問い合わせへ束縛し、合成の中間点でも照合します。
`encoding.format(container)` で得た表現識別子は入力対応・結果 observer にも使えます。解釈を変える際は明示した対応が必要です。
検証の費用も要求に含め、継続実行では不正な結果を返す前に状態を閉じます。
`usage` は報告資源量、`diagnostics` は候補の推定・除外・選択理由です。
`foundation.evaluation.explain(ir)` は計画の依存・前提・実体化位置を評価せずに表示するための情報を返します。
報告 bytes は実測 peak memory ではありません。
RegExp の最終文字列も展開前にサイズを確認し、索引・断片・文字列の生成を計上します。
参照観測を組み合わせる `QueryInterpretation` も Evaluation を受け取り、部分文字列の列挙や切り出しを計上します。
`MachineRewriter` の複製・編集・native 表の公開も同じ予算を使い、途中失敗では draft を閉じます。
公開した表の常駐資源はその要求内で二重に計上しません。
config 実行の診断には入力位置・規則・フィールド・式の由来を含めます。
native 命令から元の Machine 式への対応は lowering が保持し、読込済み成果物では配置上の位置を報告します。
入力の長さを変える対応は `InputCorrespondence.restore_position` で診断位置も復元できます。
一括・継続実行とも内部位置を保持し、復元できない位置は明示します。復元失敗で元の例外を隠しません。
lexer の入力 domain 違反は、未確定 chunk を含む絶対位置と `input-domain` を返します。
`compare_failures()` は診断コード・復元位置・フィールド名を比較し、同じ例外クラスだけでは一致としません。
結果対応は `prefix_safe` の宣言または `ResultContinuation` で継続実行に接続します。
入力・結果対応の stream factory は要求の `Evaluation` を受け取り、初期化も予算へ計上します。
構築途中で失敗すると、既に開いた状態を閉じ、消費済みの資源量を保持します。
終了時に例外が出ても全所有者の close を試み、元の失敗は補足診断付きで保持します。
終了処理が失敗した診断には `cleanup_failed` が付きます。`Undefined` であっても、
合成の拒否や別の受理経路で隠さず、観測比較の意味上の結果としても扱いません。
明示的な close の例外は全所有者を処理した後に返し、再度の close は何も行いません。
`ResultContinuation` は chunk 間の未確定結果を保持し、`ObservedChunk` で確定境界と終了を返します。
provenance は結果側の確定境界まで保持します。診断のラッパーも元のコード・位置・path を残します。

真偽以外の `Analysis` も要求内で共有できます。依存を持つ解析の `compute` は、
`yield from checkers.analysis_request(dependency, snapshot, evaluation, options=...)` で値を受け取ります。
`Request[T]` の戻り値はこの境界でも `T` として推論され、呼び出し側で `cast()` は不要です。
外側は `checkers.analyze(...)` で実行します。依存は非再帰で評価し、循環・未完了の結果を拒否します。
長期キャッシュの有無にかかわらず要求内の共有を保ち、不変性検査と結果の常駐量も予算へ計上します。
キャッシュ済み結果の観測にも新しい要求の上限が適用されます。
解析定義の Stage と `compute` は registry 内で固定します。同じ callable object の再利用は可能ですが、
等値な別の callable による置き換えは、登録時・解析要求時ともキャッシュ検索前に拒否します。

## 共通コンパイラ機構の試作

次の五つの機構は、具体的な target に依存せず、既存の IR・変換契約・Evaluation を利用します。
利用例は [compiler_infrastructure.py](examples/compiler_infrastructure.py)、登録実装は
[nn_demo.compiler_tools](examples/extension/src/nn_demo/compiler_tools.py) にあります。

| 機構               | API                                                                                                  | 試作の範囲                                                                                                                             |
| ------------------ | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| 登録可能な書き換え | `foundation.rewriting.Patterns`、`RewritePattern`、`rewrite_region()`                                | pure Region の型を保存する置換。読み取り専用の match と編集を分離し、benefit・登録順で適用。生成した式と利用側を固定点まで再訪         |
| 調査・再現         | `pipeline.PipelineRegistry`、`PipelineRunner`、`Recipe`、`Reproducer`                                | 変換の型・段階・観測対応・前後条件を検査。測定値と snapshot の保持方針を選び、入力・recipe・metadata を保存・再実行                    |
| 拡張一式           | `extensions.Extension`、`Registration`、`Extensions.build()`                                         | 依存閉包・循環・export の衝突を事前検査。登録・manifest・実際の登録先の検査を一つの Registration にまとめ、全 installer の終了後に検査 |
| データフロー解析   | `foundation.dataflow.Lattice`、`FlowProblem`／`solve()`、`DependencyProblem`／`solve_dependencies()` | 到達性を伴う伝播と、順序付きの依存値を読む解析を区別。join、順序、transfer、任意の widening を外部定義し、既存の `Analysis` へ登録     |
| 合成の費用判断     | `composition.Factor`、`Strategy`、`plan_composition()`                                               | 因子順序を保持し、結合順序と遅延／実体化の候補を費用比較。`Workload` による問い合わせ回数と候補数の上限を使用                          |

```sh
PYTHONPATH=examples/extension/src uv run --no-sync python examples/compiler_infrastructure.py
PYTHONPATH=examples/extension/src uv run --no-sync python examples/compiler_infrastructure.py --save /tmp/nn-pipeline.json
PYTHONPATH=examples/extension/src uv run --no-sync python examples/compiler_infrastructure.py --replay /tmp/nn-pipeline.json
```

この例は、重複した言語の和を簡約し、Machine → 決定化 → Encoded へ進めます。
式に現れる記号をデータフロー解析し、Boolean product では問い合わせ 1 回と 1,000 回で選ばれる
遅延／実体化の計画を表示します。後者の費用式は試作用の推定であり、実測性能を表しません。
選んだ計画は既存の `automata.product()` と `machine.opt.finite_table()` で構築します。

`rewrite_region()` の `max_rewrites`、`solve()` の `max_updates` に達すると `converged=False` を返します。
`require_convergence()` はその結果を拒否します。資源予算の超過は `ResourceLimit` で、反復打ち切りとは別です。
書き換えは sweep ごとに到達する式の worklist を再構築します。型を変える置換、impure Op の書き換え、
増分 use-list の更新は書き換えドライバの対象外です。型・段階を変える変換は
`foundation.expressions.convert_region()` を使い、到達する値を一度ずつ別 Region に構築できます。
規則の意味保存や抽象領域の法則は実装側の契約であり、
適用・収束しただけでは Property の Evidence を発行しません。
データフロー解析は到達していない地点と bottom を区別し、join／widening の上界条件と、観測した
transfer の単調性を検査します。callback 内部の計算も渡された Evaluation へ計上します。

`PipelineRunner` は調査用に各変換の境界を実体化し、`runner.trace` に前後の IR と診断を保持します。
`TracePolicy("all" | "failures" | "none", retain=...)` で snapshot の保持を選び、
`measure=` で拡張固有の測定値を記録できます。これは trace の参照保持方針であり、
Evaluation 内の結果共有や peak RSS の上限を意味しません。
失敗時も完了した段階と失敗した段階の trace を残します。時間は実測 ns、bytes は既存の報告資源量です。
`Reproducer.capture()` は入力 codec を使って初期 IR・recipe・実行予算を保存します。
`foundation.assembly.RegionCodec` は、host に束縛した型・Op schema を用いて式 DAG を保存・復元します。
属性の text 形式は共有を平坦な参照で保持し、任意精度整数・bytes・浮動小数点のビット表現を保存します。
semantic domain の復元と照合は上位の `InputCodec` が担当します。再実行には同じ定義を実装する
host・codec の登録が必要で、保存データから callback を復元したり module を自動 import したりしません。
この試作も現行形式のみを扱います。読み込みの Evaluation と、replay の実行予算は明示的に分けられます。
`replay(..., evaluation=request)` を指定した場合は、呼び出し側の要求を入力復元から共有します。
`capture(..., metadata=...)` には拡張の版や語彙 hash などを記録でき、
`replay(..., expected_metadata=...)` は decode の前に完全一致を検査します。
metadata の生成・選択は host の責務で、自動で環境を固定する機構ではありません。旧 metadata 無しの形式も読めます。

拡張の export は登録種別と DefinitionKey の組です。installer は factory が新しく作った host 内に
登録を限定し、verifier は実際の提供内容を検査します。構成に失敗した host は返しません。
必要な所有者の終了処理は `discard=` に指定できます。任意の Python callback が起こす外部副作用の
rollback は行いません。bundle の登録自体は Checker や変換へ信頼を付与しません。

合成の結合順を変えるには `associative=True` で結合法則を明示します。未指定なら元の左結合です。
各 strategy は同じ意味の操作を実装し、実行時の前提を自身でも検査します。
費用が不明な候補も保持し、予算による除外には推定値ではなく申告された資源量の下限だけを使います。
`max_candidates` は区間ごとの保持候補数を制限し、打ち切りは `bounded-composition` と `plan.bounded` に残ります。
同順位は分割位置・strategy の登録順で決めます。大域的な最適性は保証しません。
費用は因子の出現回数ごとに合算します。実体化の局所 setup 費用には入力列挙の費用を含め、
その後の問い合わせ費用は実体化後のものを使います。因子間のキャッシュ共有や peak RSS は推定していません。

## REIR を外部拡張として使う

[nn-reir](examples/reir_extension/README.md) は独立した配布パッケージです。
REIR の基本 7 演算、Boolean 演算、順序付き rank 出力、Boundary、正規方程式と暗黙の selector を
`src/naughtynodes` の外側で定義します。bpe2regex の語彙、merge 規則、前処理、runtime はユーザー側に残ります。

そのために次の粒度の共通 API を追加しています。

| 共通の責務       | API                                                        | REIR での使用                                                                           |
| ---------------- | ---------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| 可変長の演算項   | `OpSchema(variadic=..., minimum_variadic=...)`             | n-ary Concat／Alternate。固定 prefix と同型の tail を検査し、保存にも同じ schema を使用 |
| 共有した式の走査 | `graphs.fold_dag()`、`expressions.fold_region()`           | operand の順序と重複使用を保持。幅、nullable、first／last、出現数、微分、source の構築  |
| 依存する抽象値   | `dataflow.solve_dependencies()`                            | operand ごとの値を受ける単調解析。非単調な構造計算には DAG fold を使用                  |
| 出力を保つ商     | `machine.quotient.minimize_outputs()`                      | 拒否 `None` と rank／`False` を分け、旧状態から新状態への対応を返す                     |
| 代数上の状態消去 | `machine.elimination`                                      | 半環・閉包を引数に取り、source の文字列構文から独立。標準 ECMAScript backend も共用     |
| 非加算的な費用   | `foundation.search.Objective`、`select()`、`beam_search()` | 最終 source や圧縮後サイズを実測し、部分候補の proxy と区別。元候補を必ず保持           |

```sh
PYTHONPATH=examples/reir_extension/src uv run --no-sync python examples/reir_compiler.py
PYTHONPATH=examples/reir_extension/src uv run --no-sync python examples/reir_compiler.py --save /tmp/reir.json
PYTHONPATH=examples/reir_extension/src uv run --no-sync python examples/reir_compiler.py --replay /tmp/reir.json
```

通常の言語和、順序付き出力、境界付き言語は別の意味型です。`pure=True` は演算が副作用を持たないという
宣言であり、和の可換性や冪等性の宣言ではありません。tagged の選択肢を並べ替えたり重複除去したりしません。
可変長の純粋な言語の後に異なる rank の候補が続く組合せも、バックトラック順序を隠さないよう保守的に拒否します。
Boundary は source 化するまで独立した入力記号であり、全受理経路で個数が 1 のときだけ capture に写します。
方程式は参照を持つ別 Stage に置き、負の再帰をデータフローの固定点へ渡さず、正の入力消費で検査・評価します。
plain regex への巨大な展開は出力予算で停止します。探索の最適性、全量 BPE の単一境界 regex への展開、
PCRE2 subroutine 出力はこの試作の保証には含めません。

実ワークロードの差し替えと再実行方法は [check_bpe2regex.py](examples/reir_extension/check_bpe2regex.py) と
[拡張の説明](examples/reir_extension/README.md) にあります。bpe2regex のソース自体は変更していません。

## 所有権、保存、検証

`EncodedBody` は、標準・外部を問わず `StorageContract.publish()` で公開した `OwnedStorage` を保持します。
layout の構築条件、binding、所有権、不変性、資源量をこの契約にまとめます。
`measure` は局所的な資源を、`children` は依存する所有者を返します。
共有した子の資源列を複製せず、要求内で所有 DAG を一度観測します。途中失敗した所有者は完了扱いにしません。
独自の資源観測手続きを持たない Machine relation も、共通の不変値走査で保持データと `OwnedStorage` を観測します。
状態数・遷移数はデータ構造から推測せず、relation または Resident の明示的な申告を使います。
有限 domain の記号値にも再帰的な不変性を要求します。凍結 dataclass の独自記号を使用できますが、
内部に可変な値を持つ記号は構築時・読込時に拒否します。
変換元の由来は `SnapshotOrigins` が成果物の生存期間に沿って保持し、解析キャッシュから独立しています。
段階をまたぐ Evidence の移送には、adapter による対応検査が必要です。

`encoded.serialization` の `dumps()`／`loads()`、`save()`／`load()` は登録した Codec を使います。
標準 codec は有限 Boolean／subsequential CSR とその記号対応 adapter、register の受理表・値出力表、語関数の pipeline、
自然数重み付き出力、lexer、ranked rewrite を扱います。
lexer の codec は公開 token 種別・skip・規則順位を保持し、読込後も一括実行と継続実行に使えます。
capture の codec は native trace 表を子として所有し、group 名・観測定義とともに保存します。
記号 codec とモデルの意味論パラメータも保存し、読込時に必要な定義と構築条件を検査します。
register の codec は scalar 命令と任意精度整数を共有し、語の出力・選択方式・終端の拒否と空出力も保存します。
標準の値出力 codec は、入出力・独立したフィールドの有限記号や非列挙の整数 domain を保存します。
有限記号には要素 codec、整数 domain には上下限の記述を使い、読込時に scalar 表現との一致を検査します。
要素一覧を持たない有限整数番号 domain は要素数を保存します。読込後も番号の表示用 decoder は推測しません。
`ArtifactContext` が host の登録と Evaluation を全 codec に渡し、独立したフィールドにも適用します。
合成因子間の domain と storage の共有は参照として保存し、未定義・循環する参照を拒否します。
codec が `children` で宣言した依存 DAG を非再帰で処理し、深い合成も平坦な参照表へ保存します。
JSON の共有 payload も展開前に検証し、エスケープ後の文字列と bytes の生成費用を予算内に確保します。
読込時の `ArtifactContext.snapshot()` は同じ定義を参照する親同士で新規 snapshot を共有します。
`loads(data, domains={0: alphabet.type})` のように、成果物の `domains` 表の番号を既存型へ束縛できます。
記号の型・値・順序と値域を検査し、独立した成果物を同じ名目的な domain で接続します。
未指定の有限 domain は新しく作成します。`context` を省略した場合、明示した束縛の Context を使います。
読込後の解析は layout から再検査し、
変換元 snapshot に結び付いた到達性の証拠を保存データから復元したことにはしません。
外部 module を成果物から自動 import しません。
開発中の API・保存形式には版管理や互換 alias を置かず、現行形式だけを扱います。

Checker の信頼は host が与えます。未検証の解析候補は Certificate として独立検証器へ渡せます。
依存する性質の導出は Checker から `Derive` を返して宣言します。Evaluation が非再帰で評価し、
長期キャッシュの容量にかかわらず要求内の依存を共有します。循環は拒否し、Unknown は再検査できます。
Request の失敗時も待機中の generator をすべて閉じます。終了時の例外は元の失敗を置き換えず、
補足診断として残し、再利用不可の結果は除去します。
語の Functional／Unambiguous の反証は、snapshot・観測・scope に束縛した `Refuted` と構造的な `WordWitness` を返します。
`counterexample.decode(Evaluation())` で元の記号と二つの経路を取得できます。
記号の復元が未対応でも反証は保持され、独自記号を IR の Attribute 型へ制限しません。
Boolean 言語の `automata.equivalent()` も構造的な `StructuralWord` を返し、
`Inequivalent.counterexample.decode(Evaluation())` で意味上の反例語を取得します。
非等価という判定は記号復元の成否から独立し、比較した二つの snapshot と観測に束縛されます。
Boolean product は束縛済みの witness を共有し、合成深度に比例した復元の呼び出し段数を作りません。
語関数の `OutputInequivalent.decode(Evaluation())` は、反例入力と左右の出力を同じ要求で復元します。
拒否の `None`、受理した空語の `()`、終端出力を区別します。復元の資源不足でも非等価の判定は残ります。
native の語変換合成は、等価性検査でも必要な完全 config を順に取得します。
空入力の終端結果で分かる差異は全到達表を作らず返します。実体化と比較の作業領域・出力語も予算へ計上します。
`automata.equivalent()` は Boolean 受理と語関数それぞれについて、同じ観測を持つ異なる config 表現を比較します。
CounterMachine／RegisterMachine の Boolean 受理も、有限到達部分を構築できれば ExistentialAcceptor と比較できます。
表層へ渡した実行設定の Planner・Checkers で両入力を有限な表現へ準備し、元の snapshot に判定を束縛します。
比較用の `BinaryKernel` は、左の `requires`／`capabilities` と右の `right_requires`／`right_capabilities` を
別々に指定します。直接実行でも両側の前提を検査し、準備探索はその kernel が要求する表現を使います。
外部表現を標準の native 表へ変換することは必須ではありません。
左右・kernel 間の探索を交互に進め、検証済みの組が見つかった後は最大32回の追加探索で選びます。
手数、kernel の priority、経路の priority の順に比較し、打ち切りを `bounded-comparison` に記録します。
準備経路は恒等対応と、明示された有限記号の全単射 `SymbolPermutation` を扱います。
複数段の入出力対応を合成し、比較用の表を元の domain に戻すことで、反例も元の記号で復元します。
多対一の対応や逆対応の不明な経路は除外し、有限性や実装を確認できない場合と資源不足は `EquivalenceUnknown` を返します。
`validation.compare_execution()`、`compare_failures()`、`check_storage()`、`check_failure()` は拡張にも使える検証手順です。
サンプル比較には `source_result=ResultContract(...)` を渡します。値表現・入力範囲を検査し、
既定の比較は公開時と同じ構造検査を行い、その検査と型を区別した比較の計算量・作業領域を要求に計上します。
内部データを構造検査できない結果には、`ResultContract.equal` に専用の比較手続きを指定します。
失敗位置の比較にも入力対応を適用し、比較中の資源不足は中断として返します。
有限サンプルの一致から Evidence を発行しません。

## モジュール境界

| 配置                                             | 責務                                                                                        |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| `foundation/`                                    | 型・式・不変 snapshot・評価・所有権・観測対応・書き換えドライバ・式の保存・データフロー解析 |
| `algebra/`、`transition.py`、`semantics/`        | 小さな代数能力、schema、意味ごとの観測                                                      |
| `algebraic/`、`lexical.py`、`ranked.py`          | 意味の異なる高位表現を分離                                                                  |
| `machine/`                                       | 遷移関係・config program・解析・同段階の変換                                                |
| `encoded/`                                       | layout と kernel。`lowering/` の adapter が Machine と接続                                  |
| `targets/`                                       | target 固有の表現と backend                                                                 |
| `planning.py`、`execution.py`、`properties.py`   | 段階に依存しない探索・問い合わせ・証拠                                                      |
| `pipeline.py`、`extensions.py`、`composition.py` | 明示的な変換手順と再現、拡張 bundle、合成費用探索の試作                                     |
| `standard.py`、`compiler.py`、`models/`          | 標準登録、コンパイル、表層 API                                                              |
| `src/_naughtynodes/`                             | Python 非依存の C++ core と nanobind binding                                                |

異なる段階の Op を同じ Region に置かず、adapter だけが段階間の対応を扱います。
空の将来用パッケージは置きません。依存方向は Import Linter で検査します。

## 検査と配布

```sh
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run lint-imports
uv run pytest tests examples/native_extension/tests
uv build --no-sources --out-dir dist/check --clear
uv run --no-project python scripts/release.py check dist/check
```

テストには native の境界・生成スタブ・遅延計画・観測対応・証拠・予算・保存の往復・外部拡張が含まれます。
GitHub Actions は CPython 3.12〜3.15 を 3 OS で検査します。リリース時には sdist から全対象の wheel を
ビルド・インストールして検査し、全件の成功後に同じ成果物を PyPI へ公開します。
公開認証には Trusted Publishing を使います。初期設定は [RELEASING.md](RELEASING.md) にまとめています。
`benchmarks/` は状態数、辺数、合成深度、入力長、配置の再利用による計測を提供します。
`benchmarks/word_execution.py` は入力長・出力幅・共有深度を変え、一括・逐次・自動選択を比較します。
`uv run python benchmarks/minimization.py --quick` は単項・非巡回・一般の DFA を規模別に生成し、
共通準備・各最小化 kernel・表層による自動選択の時間と報告資源量を比較します。
計測は報告 bytes とプロセスの peak memory を分けます。
