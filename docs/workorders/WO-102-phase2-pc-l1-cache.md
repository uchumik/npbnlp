# WO-102 フェーズ 2: poisson_correction に文脈ごとの引き分布キャッシュ(L1)を入れる(結果は厳密に同一)

作業ツリー: `/mnt/d/Work/build/npbnlp-lpbc`(ブランチ `feat/lm-lpb-cache`)。WO-101(`_lpb` キャッシュ)の未コミット変更の上に積む。
**このディレクトリ以外は変更しない。** lm/ の変更はユーザー承認済み(2026-10-25、L1 のみ)。**rd/ は変更しない。**

## 背景(フェーズ 1 の測定、worktree npbnlp-pc)
`hpyp::_estimate_length` → `_sample` → `context::sample` が、1 文字引くたびに root レストランの全文字種 k で `m->lp(k, this)` を評価し
`rd::ln_draw` で引く。呼び出し中モデルは変わらない。ma 200 文で draws 1,496,308 に対し異なる文脈ノード 2,086、
文脈ノード h ごとに分布を 1 回だけ作れば計算量の 99.6% が消える。L2(ノードごとの HPYP 成分)は不要と判断した。

## 実装内容
1. `_estimate_length` の 1 回の呼び出しの中だけで生きるキャッシュ(関数ローカルのオブジェクト)を作り、並列ループの全スレッドで共有する。
   呼び出しが終われば捨てる(メンバや static に状態を残さない)。
   - キー: 文脈ノード `context*`(`_sample` で `h->sample(_base)` を呼んでいるときの h)
   - 値: 正規化済み確率ベクトル p(`rd::ln_draw` が内部で作るのと同じもの)と合計 c
   - 文字種の並び k(root レストランの走査順)は呼び出し中不変なので、最初に 1 回だけ作ってキャッシュに持つ。
     既存 `context::sample` と同じ走査(root の `_restaurant` の `cbegin()`〜`cend()`)で作ること。
   - 引くときは `k[rd::draw(c, p)]`。`rd::ln_draw` の正規化部分(z の lse の累積 → `p[i] = exp(t[i]-z)` → `c += p[i]`)を
     **同じ式・同じ順序で** lm 側に書き写す(rd/ は変えない)。サイズ 1 のときの扱い(乱数を消費せず 0)も合わせる。
   - 同期: `std::shared_mutex`。参照は shared lock、外れたらロック外で計算し、unique lock で登録(既に他スレッドが登録済みなら自分の結果は捨てて登録済みの方を使う。値は同一)。
   - メモリ上限: 環境変数 `NPBNLP_PC_CACHE_MB`(既定 1024)。登録済みの合計が上限を超えたら新規登録をやめる(結果は変わらない)。
2. 既存の `context::sample(lm*)` と `rd` の関数は変えない。必要なら context に新しい関数(例: root の文字種の並びを返す、または文字種ごとの lp ベクトルを作る)を追加する。
   `_sample` は既存シグネチャを残し、キャッシュを受け取る新しい関数を追加してよい。
3. 環境変数(起動時に 1 回読む):
   - `NPBNLP_PC_CACHE=0` で無効(今と完全に同じ経路を通る)。既定は有効。
   - `NPBNLP_PC_CACHE_CHECK=1` で、ヒットのたびに今の経路(`m->lp(k, h)` を全 k で評価 → 書き写した正規化)で p と c を作り直し、ビット比較(`memcmp`)する。不一致なら cerr に出して `throw "pc cache mismatch"`。
   - `NPBNLP_PC_CACHE_STATS=1` のとき、`_estimate_length` の呼び出しごとに cerr へ `PC_CACHE wall_s=<> draws=<> hits=<> entries=<> mem_mb=<>` を 1 行。計数はスレッド別に貯めて最後に合算(ホットパスに atomic を置かない)。
4. WO-101 の世代カウンタ・`_lpb` キャッシュには触らない。

## 書き写した正規化が rd::ln_draw と一致することの検査
`lm/src/test.cc`(lm_test)か新しい小さなテストプログラムで:
`seed::create()->set(s)` で乱数を固定 → `rd::ln_draw(t)` の結果 i1、同じ seed に戻して → 書き写した正規化 + `rd::draw(c, p)` の結果 i2、
を長さ 1〜5000 のランダムな対数確率ベクトル 10,000 本で比較し、全一致を確認する
(generator がスレッド別エンジンなら単一スレッドで行う。seed の戻し方は rd/ の実装を読んで決める)。

## 規約
タブインデント、K&R、1 行 1 文、メンバは `_` 前置、例外は `throw "message"`、ログは cerr、コメントは数式とアルゴリズムの説明だけ。
書き写した正規化には「rd::ln_draw と同じ式・順序であること」を 1 行コメントで残す。
追跡されている CMake 生成物を git checkout/restore で戻さない。git commit しない。実行ファイルを git add しない。

## ビルド
```
cd /mnt/d/Work/build/npbnlp-lpbc
make -j8 2>&1 | tail -5     # 全ターゲット rc=0
```

## 受け入れ基準(スモークのみ、長時間の学習はしない。スレッドは 4 まで)
```
cd /mnt/d/Work/build/npbnlp-lpbc
NPBNLP_PC_CACHE_CHECK=1 NPBNLP_LPB_CACHE_CHECK=1 NPBNLP_PC_CACHE_STATS=1 ./ma/src/ma --train exp/wo101/ma200.txt --model exp/wo101/ma.pc.model --dic exp/wo101/ma.pc.dic -n 1 -m 20 -l 2 -k 50 --epoch 2 --init_epoch 1 --threads 4 --floor 1e-12 < /dev/null > exp/wo101/ma.pc.out 2> exp/wo101/ma.pc.err; echo rc=$?
grep -c "PC_CACHE " exp/wo101/ma.pc.err; grep "PC_CACHE " exp/wo101/ma.pc.err | head -3; grep LPB_CACHE exp/wo101/ma.pc.err
```
1. rc=0、mismatch 0、hits>0。
2. 上の rd::ln_draw 一致検査が全一致。
3. 速度の目安: 同じ ma スモークを `--threads 4` で `NPBNLP_PC_CACHE_STATS=1` のまま `NPBNLP_PC_CACHE=1` と `=0` で 1 回ずつ実行し、PC_CACHE 行の wall_s 合計と `/usr/bin/time -f "%e s %M KB"` を報告(=0 のときも wall_s は出す)。
4. `NPBNLP_PC_CACHE=0` のとき新しい経路を一切通らないことをコードで示す。

## 報告
変更点の要約、上の 1〜4 の出力そのまま、気づいた懸念。
