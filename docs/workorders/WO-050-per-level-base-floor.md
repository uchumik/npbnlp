# WO-050 ne: 基底測度の床を段ごとに分ける

承認: 2026-08-31（本人）

## 問題

`ne` の言語モデルは `ma` より 1 段深い。

```
ma : _word (hpyp)  -> _letter (vpyp)                   2 段
ne : _chunk (hpyp) -> _word (hpyp) -> _letter (vpyp)   3 段
```

`hpyp::set_h` は `_base` を辿って鎖の最下段まで同じ値を配る。`nnpylm::set_h` /
`nphsmm::set_h` も `_chunk` と `_word` の両方に同じ値を渡す。結果 `--floor` は
**「チャンク→語」と「語→文字」の両方に同一の上限**を当てている。

2 段は自然なスケールが桁で違う。`hpyp::_lpb(chunk&)` は L 語ぶんの語コストを
積み上げるので、チャンク段の上限は「何語まで連結してよいか」を直接決める。
`--floor 1e-2`（-4.6 nat）では連結が構造的にタダになり、実測で
**94.1% の文が 1 チャンクに潰れ、97.2% が unk 辞書 id、epoch 4 で SIGSEGV**。

床を浅くしてチャンクを許そうとすると、同時に語段も壊れる。両者を独立に
動かせないことが、固有表現 / 句 / 節という粒度調整を妨げている。

## 方針

段ごとに床を持つ。`hpyp::set_h` の下向き伝播をそのまま使えば `tg/` だけで書ける。

```cpp
void nnpylm::set_h(double chunk_h, double word_h) {
	_chunk->set_h(chunk_h);   // 鎖を降りて _word/_letter も chunk_h になる
	_word->set_h(word_h);     // 語段以下を word_h で上書き
}
```

**`lm/` は変更しない。**

## 変更点

1. `tg/include/nnpylm.h` / `tg/include/nphsmm.h`
   - `double _hl_word;` を `_hl` の隣に追加
   - `virtual void set_h(double chunk_h, double word_h);` を追加。既存の
     1 引数 `set_h(double h)` は `set_h(h, h)` に委譲して残す（load 互換）

2. `tg/src/nnpylm.cc` / `tg/src/nphsmm.cc`
   - コンストラクタで `_hl_word = DEFAULT_H`
   - 2 引数 `set_h` を上記の順序で実装。`nphsmm` は全クラス k について
     `(*_chunk)[k]->set_h(chunk_h)` の後に `(*_word)[k]->set_h(word_h)`
   - `_resize()` が作る新クラスにも同じ順序で適用
   - save は `_hl` の直後に `_hl_word` を末尾追記
   - load は `_hl` を読んだ後に `_hl_word` を試し、**読めなければ `_hl` にフォールバック**
     （旧モデルは一括床だったので、それが正しい復元になる）。その後 `set_h(_hl, _hl_word)`

3. `tg/src/ne.cc` / `tg/src/chunking.cc`
   - `--word_floor <確率>` を追加。`<= 0` は `throw "invalid --word_floor";`
   - **未指定なら `--floor` の値に従う**（現行および走行中の実験と完全に同じ挙動）
   - usage に 1 行

`ma` / `ws` は 2 段しかないので変更しない。

## 受け入れ基準

- `--floor X` だけを渡したとき、この変更の前後で**同一の結果**になること（段が分かれても
  値が同じなら現行と同一）
- `--floor 1e-2 --word_floor 1e-30` が動き、`1e-2` 単独のときの文まるごと 1 チャンク化
  （94.1%）が解消すること
- 旧モデルの load で `_hl_word` が `_hl` に落ちること
- `ne` / `ch` がビルドでき、usage に `--word_floor` が出ること

## 規約

タブ / `throw const char*` / cerr / メンバ `_` 前置 / serialize は末尾追記 /
コード内コメントは数式とアルゴリズムのみ。
