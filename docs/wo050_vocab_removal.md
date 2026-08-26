# WO-050: 外部 `_v` 指定の撤去

## 変更ファイル

| ファイル | 変更 |
|---|---|
| `ma/src/npylm.cc`, `ma/include/npylm.h` | no-op の初期 `set_v` と `set(int)` を撤去（コメントアウト） |
| `ma/src/phsmm.cc`, `ma/include/phsmm.h` | 初期 `set_v`、追加時の `set_v`、`set(int,int)` を撤去；`set_k(int)` を追加 |
| `ma/src/tokenize.cc` | `--vocab/-v` と `lm.set(vocab)` を削除 |
| `ma/src/ma.cc` | `--vocab/-v` を削除；`set(vocab,K)` を `set_k(K)` に変更し、単独の `set` を削除 |
| `tg/src/nnpylm.cc`, `tg/include/nnpylm.h` | 初期 `set_v` と `set(int)` を撤去（コメントアウト） |
| `tg/src/nphsmm.cc`, `tg/include/nphsmm.h` | 初期・リサイズ時の `set_v`、`set(int,int)` を撤去；`set_k(int)` を追加 |
| `tg/src/ihmm.cc`, `tg/include/ihmm.h` | `set(int,int)` をコメントアウト（既存の `set_k` は維持） |
| `tg/src/chunking.cc` | `--vocab/-v` と `chunker.set(vocab)` を削除 |
| `tg/src/ne.cc` | `--vocab/-v` を削除；`set(vocab,K)` を `set_k(K)` に変更 |
| `pa/src/ipcfg.cc`, `pa/include/ipcfg.h` | 初期・リサイズ時の `set_v`、`set(int,int)` を撤去；`set_k(int)` を追加 |
| `pa/src/pa.cc` | `--vocab/-v` を削除；`g.set(vocab,K)` を `g.set_k(K)` に変更；load 後の説明を更新 |
| `pa/src/cyk.cc` | 不要な旧コメントを削除 |
| `re/src/hsmm.cc`, `re/include/hsmm.h` | 初期 `set_v` と `set(int)` を撤去（コメントアウト）；`C/P` は理由コメント付きで残置 |
| `re/src/koyomi.cc` | `--vocab/-v` と `lm.set(vocab)` を削除 |

`lm/` は変更していない。`set()` の宣言・実装は履歴参照用にコメントアウトし、呼び出し側だけ削除または `set_k()` に置換した。

## 挙動が変わる箇所

撤去前の外部初期値と、撤去後に `hpyp/vpyp` が持つ初期値を示す。撤去後は `_v=1` から学習される。

| 箇所 | 撤去前の初期 `_v` | 撤去後の初期 `_v` |
|---|---:|---:|
| `pa` の非終端モデル | 1000 (`_nonterm->set_v(_K)`) | 1 |
| `pa` の文字モデル | 50000 (`C`) | 1 |
| `re` の文字モデル | 5000 (`C`) | 1 |
| `re` の音素モデル | 5000 (`P`) | 1 |
| `ws` CLI | 1 | 1 |
| `ma/ch/ne/pa/kym` CLI | 5000 / 5000 / 5000 / 50000 / 5000 | 1 |

前半 4 行は学習結果が変わる意図した変更である。CLI の値は外部指定経路を除去したため、対応する種まきは行われない。

## `set_k`

新設したシグネチャは次の 3 つである。

```cpp
void phsmm::set_k(int k);
void nphsmm::set_k(int k);
void ipcfg::set_k(int k);
```

いずれも `k <= 0` を無視し、`_K = k` と `_k = min(_k, _K)` を行う。語彙モデルには触れない。

## ビルドと確認

- `make ws ma ch ne tg pa kym 2>&1 | tail -30`: 成功。
- usage: `ws`, `ma`, `ch`, `ne`, `tg`, `pa`, `kym` の全てで `--vocab` が消えていることを確認。
- 各バイナリへの `-v 5000`: 全て `invalid option -- 'v'` となることを確認。
- OpenMP 無効 CMake 構成: `ws`, `ma`, `ch`, `ne`, `pa` はコンパイル・リンク成功。`tg` と `kym` はソースのコンパイル成功後、既知の ICU 74 シンボル不足（`u_errorName_74` 等）でリンク失敗。`kym` では既存の `io.h:61` `-Wreturn-type` 警告も確認した。
- `ctest --output-on-failure`: 12 件中 4 件が成功。`test_serialize_compat` は既存の `hpyp::set_base` 未解決シンボルで失敗し、残り 7 件はテスト実行ファイル未生成で未実行（今回の変更とは無関係）。

## コメント整理

`pa/src/pa.cc`、`pa/src/ipcfg.cc`、`pa/src/cyk.cc` と今回の変更ファイルから、移植履歴・旧実験・デバッグ出力・旧実装の死んだコメントコード・自明なラベルコメントを削除した。`set()` の撤去コメントは指示どおり残した。

残した／追加した式の説明は、`pa/src/ipcfg.cc` の `P(B,C|A) ∝ P(A|B,C)P(B,C)`、log-domain の root slice 計算（`log(be)+table`）および、load 後も letter モデルが根到達時に `_v` を学習する理由に限定した。
