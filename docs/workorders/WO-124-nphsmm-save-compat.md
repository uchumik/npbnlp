# WO-124: nphsmm(ne)の保存形式を main 互換+マーカー付き拡張にし、2 種の旧形式を読めるようにする

承認: 2026-12-03 ユーザー(案 1。このブランチでの扱い。main へ入れるかは後で判断)

## 背景
- main(と merge-base bfb659d)の `nphsmm::save` の並び:
  `_n _m _l _k _v _K _a _b` → `int n` + `_prior[n]` + `_cprior[n]` → `_class` → 各 k の `_chunk[k] _word[k] _letter[k]`
- このブランチ(f27da1f 以降)の並び:
  `_n .. _b` → `_class` → 各 LM → `int n` + `_prior[n]` + `_cprior[n]`
  → `_dur_mu _dur_kappa _dur_r(double) _max_chunk(int) _hl _hl_word(double) _cn(int)`(マーカーなし。古いものは途中で切れている)
- origin/main 取り込みのマージ結果は後者のままで、main で保存した ne モデルが読めない。

## 仕様
### save(新形式)
1. main と同じ並びで `_n .. _b` → `n, _prior, _cprior` → `_class` → 各 LM を書く(main の save とバイト単位で同じ前半部)。
2. 続けて拡張部: マジック 8 バイト `"NPHSMMX1"`、版数 `int 1`、
   `_dur_mu _dur_kappa _dur_r _max_chunk _hl _hl_word _cn` を今と同じ型で書く。
   将来の追加は版数を上げて末尾に足す。

### load(3 形式を判別)
- ヘッダ `_n .. _b` を読んだ直後の int を x とする。
  - **x > 8 → main 系の並び**(prior 数。現行は chunktype2::n = 32、拡張前の旧モデルはより小さいが 8 より大きい)。
    `n=x` として prior を読み、`_class` と各 LM を読む。その後 8 バイト読む:
    - EOF(0 バイト)→ **main 形式**。拡張値は既定値(`_dur_mu 0.5, _dur_kappa 2.0, _dur_r 0.0, _max_chunk 0, _hl DEFAULT_H, _hl_word = _hl, _cn = (*_chunk)[0]->n()`)。
    - マジック一致 → 版数を読み、版 1 の拡張部を読む(読めなければ throw)。
    - それ以外 → `throw "unknown trailer in nphsmm::load"`。
  - **x <= 8 → このブランチの旧形式**(x は `_class` の hpyp の次数)。x を読み戻し(`fseek` で 4 バイト戻す)、
    今のマージ結果と同じ手順(`_class` → LM → prior → 末尾の任意読み)で読む。
- どの経路でも、prior 数 n は 1..1024、読んだ double は有限であることを確かめ、外れたら throw。
- LM 構築時の chunk の次数: main 形式・旧形式でマーカーが無いものは、`_chunk` を作るときの次数が保存値と一致するよう、
  既存の `_cn` フォールバック(`(*_chunk)[0]->n()`)と矛盾しないように扱う(hpyp::load が `_n` を上書きするので実害が無いことを確認して報告)。
- 末尾で `set_h(_hl, _hl_word)` と `_update_clength()` を今と同様に呼ぶ。
- **意味の互換**: main 形式の `_prior`/`_cprior` の値が、このブランチのコードで同じ意味(同じ分布のパラメータ)として使われるかを
  コードで確認し報告する。違う場合は読み込みを変えずに、REPORT に「数値は読めるが意味が異なる」と明記する(勝手に変換しない)。

## 触ってよい範囲
- `tg/src/nphsmm.cc`(save/load と必要ならヘルパ)、`tg/include/nphsmm.h`(ヘルパ宣言)。`lm/` は触らない。
- 規約: タブ、`throw "msg"`、cerr、コメントは数式・アルゴリズムのみ。

## 受け入れ基準
試験用のモデル 3 種を小さな入力(`/mnt/d/Work/build/npbnlp/experiments/kym_core_20260826/train.input.txt` 先頭 200 行)で作る。
ne の引数は `experiments/merge_main/REPORT_fix1.md` のスモークと同じ(`--max_chunk 1` を含む)。
- **M(main 形式)**: origin/main と同じ save を持つツリーの ne で学習。`/mnt/d/Work/build/npbnlp-e2old`(origin/main 6a89b54。
  nphsmm の save/load が 92cebf0 と同一であることを `git diff` で確認)で `make ne tokenize 等必要なもの` してから使う。ソースは変更しない。
  トークナイザ(ma モデル)もそのツリーの ma で作る。
- **B(このブランチの旧形式)**: 変更前のマージ結果、または `/mnt/d/Work/build/npbnlp/tg/src/ne`(fa98b00 系、読み取り・実行のみ)で学習。
- **N(新形式)**: 修正後の ne で学習。

1. 修正後の ne が M・B・N をそれぞれ `--parse` で読み、完走し、出力文数が入力文数と一致する。
2. 小さな検査プログラム(`experiments/merge_main/wo124/` に置く、tg のライブラリにリンク)で M・B・N を `load` → `save` →
   `load` → `save` し、2 回目と 3 回目の保存がバイト一致する。M を新形式で保存したファイルの前半(拡張部の手前まで)が M とバイト一致する。
3. B を読んで保存し直したとき、`_dur_mu _dur_kappa _dur_r _max_chunk _hl _hl_word _cn` と prior 配列が B の値と一致する(検査プログラムで出力して比較)。
4. 壊れたファイル(末尾に余計な 8 バイト、途中で切れたもの)で throw し、落ちない(SIGSEGV しない)。
5. `make -j4` が通る。OpenMP 無効(`-fno-openmp` 相当)でも tg がコンパイルできる。

## 報告
`experiments/merge_main/wo124/REPORT.md`: 変更点、判別の根拠、意味の互換の調査結果、受け入れ基準 1〜5 の結果とコマンド。commit しない。
