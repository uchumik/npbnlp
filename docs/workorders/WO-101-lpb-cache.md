# WO-101: lm の基底測度 `_lpb` にキャッシュを入れる(結果は厳密に同一)

作業ツリー: `/mnt/d/Work/build/npbnlp-lpbc`(ブランチ `feat/lm-lpb-cache`、48e41e8 から)。
**このディレクトリ以外は一切変更しない。** lm/ の改変はユーザー承認済み(2026-10-25)。

## 背景(測定済み)
- ne(nphsmm)の sample の 87% が `hpyp::_lpb(chunk&)`(チャンク → 単語 LM → 文字 LM)。
  slice が全 (クラス k, 区間) で 1 回ずつ計算し、前向き `_mchain` が生き残ったクラスについて同じ値を再計算している。
- ma(phsmm)の sample の 52% が `hpyp::_lpb(word&)`。前向きでも同じ値を再計算している。
- 基底の値は「その LM と、その下の LM の状態」と「入力の内容」だけで決まる。sample 中(並列区間)は lm は読み取り専用。

## 実装内容
1. lm に**世代カウンタ**を 1 つ置く(`std::atomic<unsigned long>`、プロセス全体で 1 つ)。
   lm の状態(カウント・ハイパーパラメータ・基底のつなぎ替え)を変える**すべての経路**でインクリメントする。最低限:
   - `hpyp::add` / `hpyp::remove` の全オーバーロード(`int`/`word`/`chunk`)。`wrap::add_a` などで下位 LM へ伝播するものは下位の add/remove でも増える
   - `estimate`, `gibbs`, `poisson_correction`(`_lambda`/`_length` を変える), `set_base`, `set_h`, `set_v`, `load`,
     コンストラクタ・デストラクタ・代入演算子(アドレス再利用でキーが衝突するのを防ぐ)
   - vpyp・その他 `hpyp` 派生や `context` を直接書き換える公開経路があれば、それも全部。**grep で網羅し、報告に一覧を書く**
   - `context` の `make` は確率を変えない(客 0 のノード作成)ので不要。ただし確率を変えるものが他にあれば含める
2. **スレッドごとのキャッシュ**(`thread_local`)を `hpyp::_lpb(word&)`, `hpyp::_lpb(chunk&)`, `vpyp::_lpb(word&)`, `vpyp::_lpb(chunk&)` に入れる。
   - 参照時に世代が変わっていたら全消去してから使う(= add/remove が行われたらクリア)。
   - キーは (関数の種類, `this`, 入力の内容)。**計算が読む入力をすべて含めること。** 例:
     - `hpyp::_lpb(word&)`: 文字列 w[0..len-1] と len(w[-1], w[len] は常に 0)。`_correct` も文字列だけに依存することを確認する。
     - `vpyp::_lpb(word&)`: 上に加えて `w.m`(文字 n-gram 次数)。
     - `_lpb(chunk&)`: 各単語の id(`b[i]`)と、`b.wd(i)` の文字列。下位の単語 LM の `lp(word&, h)` が vpyp なら `wd(i).m` も読むので含める。
     - **id==1(unk)を含むため、id だけをキーにしない**(既存の `cache` クラスは id キーなので使えない)。
   - 実装時に、上の列挙が実際のコードと一致するか確認し、他に読む値(`pos` など)があればキーに足す。
3. 環境変数:
   - `NPBNLP_LPB_CACHE=0` でキャッシュを無効化(既定は有効)。起動時に 1 回読む。
   - `NPBNLP_LPB_CACHE_CHECK=1` のとき、ヒットのたびに計算し直して `!=`(ビット比較、`memcmp` か `==` で NaN なし前提)で照合し、不一致なら cerr に内容を出して `throw "lpb cache mismatch"`。
4. `_lpb` の外側の挙動・乱数の消費・出力は変えない。既存の関数シグネチャ(ヘッダの public/protected)は変えない。追加は可。
5. プレフィックス共有などの追加最適化はしない。

## 規約
タブインデント、K&R、メンバは `_` 前置、例外は `throw "message"`(const char*)、ログは cerr、コメントは数式とアルゴリズムの説明だけ(最小限)。
追跡されている CMake 生成物(`*/CMakeFiles/*`, `*/Makefile`, `CMakeCache.txt`)を git checkout/restore で戻さない。
**git commit はしない**(変更を残して報告)。ビルドした実行ファイルを git add しない。

## ビルド
```
cd /mnt/d/Work/build/npbnlp-lpbc
grep -c /mnt/d/Work/build/npbnlp/ lm/src/CMakeFiles/lm.dir/build.make ma/src/CMakeFiles/ma.dir/build.make tg/src/CMakeFiles/ne.dir/build.make   # すべて 0 であること
make -j8 2>&1 | tail -30          # 全ターゲット(lm のテスト、ws ma tg ch ne sne pa usbd kym など)が通ること
ctest 2>&1 | tail -20             # 存在すれば。不変量テスト
```

## 受け入れ基準(スモークで確認、長時間の学習はしない)
データ:
```
mkdir -p exp/wo101 && cd /mnt/d/Work/build/npbnlp-lpbc
head -200 /mnt/d/Work/build/npbnlp/experiments/S2_floor_sweep/train3k.txt > exp/wo101/ma200.txt
head -100 /mnt/d/Work/build/npbnlp/experiments/S9_data_scale/train3k.txt > exp/wo101/ne100.txt
```
1. **照合モードで不一致ゼロ**(並列でも):
   ```
   NPBNLP_LPB_CACHE_CHECK=1 ./ma/src/ma --train exp/wo101/ma200.txt --model exp/wo101/ma.model --dic exp/wo101/ma.dic -n 1 -m 20 -l 2 -k 50 --epoch 2 --init_epoch 1 --threads 4 --floor 1e-12 < /dev/null > exp/wo101/ma.check.out 2> exp/wo101/ma.check.err
   cp /mnt/d/Work/build/npbnlp/bccwj_core_ot_semi.20260719.dic exp/wo101/ne.wdic
   NPBNLP_LPB_CACHE_CHECK=1 ./tg/src/ne --train exp/wo101/ne100.txt --tokenizer /mnt/d/Work/build/npbnlp/bccwj_core_ot_semi.20260719.model --wdic exp/wo101/ne.wdic --model exp/wo101/ne.model --cdic exp/wo101/ne.cdic -n 2 -e 1 --init_epoch 1 -t 4 --floor 1e-200 < /dev/null > exp/wo101/ne.check.out 2> exp/wo101/ne.check.err
   ```
   rc=0、mismatch 0。照合が実際に走った証拠として、照合モードでは終了時(または atexit)に cerr へ `LPB_CACHE hits=<> misses=<> checked=<>` を出す(照合モード以外では出さない)。hits>0 と checked==hits を確認する。
   ne が長すぎる場合は ne100 を 50 文に減らしてよい(報告に書く)。
2. **キャッシュ無効時は変更前と同じ**: `NPBNLP_LPB_CACHE=0` でキャッシュの経路を一切通らないこと(コードで示す)。
3. **ヒット率と速度の目安**: ma スモークを `--threads 1` でキャッシュ有効/無効それぞれ `/usr/bin/time -f "%e s %M KB"` で測り、所要時間とピークメモリを報告(本計測は司令塔が別途行う)。
4. 世代カウンタをインクリメントした場所の一覧(ファイル:行)と、キーに含めた入力の一覧と根拠。

## 報告
変更ファイルと要点、上の 1〜4 の結果(コマンドの出力をそのまま)、気づいた懸念(add/remove が並列区間で呼ばれる箇所があればそれも)。
