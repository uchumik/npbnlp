# WO-125: usbd 推論専用の凍結フォーマット(`usbd_pack`/`usbd_infer`)

## 背景・目的

`sb/src/usbd`(`--parse`)は学習済みHPYLMモデル(`lm::hpy`)をロードする際、各文脈を
`unordered_map<unsigned int, arrangement>`として保持する。Phase 0測定
(`docs/hiki_fdh_compression_design_2026-12.md`参照)で、zh championモデル
(n=6, 6.6GB `.lm.nz`)で以下が判明した:

- DA(`base`/`check`)占有率はわずか6.6%(使用35,241,586 / 確保536,870,912スロット)
- **全文脈の99.99%(35,238,948/35,241,557)が項目1個だけ**
- **全項目の88.6%(47,376,994/53,507,387)が`c_w=t_w=1`のsingleton**

これは「ほぼ全文脈が要素数1個のハッシュテーブル」であることを意味し、`--parse`時の
RAM消費(21GB)の主因が`unordered_map`のノードオーバーヘッドであると強く示唆する。

本WOは、**`--parse`専用の軽量フォーマットへの変換ツール(`usbd_pack`)と、それを読んで
推論だけ行う軽量バイナリ(`usbd_infer`)を新規に追加**する。**既存の`usbd`バイナリの
学習・推論の挙動は一切変更しない**(インターフェースの純粋仮想関数ディスパッチ経由で
新実装を差し込むだけ)。

設計の全根拠・2回の外部レビュー結果(gpt-6-astra, gemini-4-carbon-high)・Phase 0実測結果は
`docs/hiki_fdh_compression_design_2026-12.md`に記録済み。本WOはその**Phase 1の実装**にあたる。

## 非目標(やらないこと)

- `lm/`配下の既存ファイル(`hpy.h`/`hpy.cc`/`sda.h`/`da2.h`/`dalm.h`)は**一切変更しない**。
  `dt::sda<V>`はテンプレートなので、新しい値型`frozen_restaurant`で**そのままインスタンス化
  して再利用**する(`cs_search`等の読み出しロジックは1行も複製・改変しない)。
- `kn`(Kneser-Ney)バックエンドの凍結化は**対象外**。`smoothing::hpy`で学習したモデルのみ。
- 量子化・Huffman符号化(Phase 2/3相当)は**今回やらない**。本WOの`v_w`/`A_j`/`D_j`は`double`の
  まま保持し、**既存`--parse`出力とbit-exact**であることを検証する
  (`docs/hiki_fdh_compression_design_2026-12.md` §3.3、Phase 1はbyte-exact基準)。
- `usbd_w`(単語モード)は対象外。今回は`usbd_l`(文字n-gram、zh/ja/thai/en championが
  使っているモード)のみ。

## 数学的背景(実装者は必ず理解してから着手すること)

`lm/src/hpy.cc::hpy::_lp(word& w, int i, int n)`(637〜662行目)が実際に計算している式:

```
lp = -log(_v)                     // 文脈なし(深さ-1)の基底測度
z  = _nz->cs_search(w, i-1, n-1)  // 既存文脈ノードを浅い順に列挙(depth=0,1,2,...)
for j in 0..z.size()-1:
    r  = _nz->val(z[j].second)          // 深さjの文脈ノード(restaurant)
    tu = r.table;  cu = r.customer
    b  = strength[j] + discount[j]*tu   // ← A_j (backoff係数)
    d  = strength[j] + cu               // ← D_j (分母)
    lp = lp + log(b) - log(d)           // log(A_j) - log(D_j) を加算(backoff項)
    if r.arrangements に w[i] のエントリ a がある:
        tuk = a.table->size();  cuk = a.customer
        p   = cuk - discount[j]*tuk     // ← v_w (当該語の寄与)
        lp  = logsumexp(lp, log(p) - log(d))
return lp
```

これは階層PYPの補間再帰 `P_j(w) = (v_w^{(j)} + A_j・P_{j-1}(w)) / D_j` を対数領域で
逐次計算しているだけ。**`A_j`と`D_j`は文脈ノード単位で決まる値**(`strength[j]/discount[j]`は
深さで決まるグローバル値だが、`tu`/`cu`はノードごとに違うので、結果の`A_j`/`D_j`もノード
ごとに違う)。これを**変換時に1回だけ計算してノードに焼き込む**ことで、推論時は
`strength[]`/`discount[]`配列への深さ添字アクセスが一切不要になる
(ユーザー指摘の「空文脈による添字ずれ」リスクをここで遮断する設計、
`docs/hiki_fdh_compression_design_2026-12.md`の該当箇所を参照)。

**重要な安全策**: `z[j].first`(`cs_search`が返す実際の深さ)と配列添字`j`が一致しない
("depth gap")可能性が理論上あることが2026-12-24にレビューで指摘され、zh championの
実データ2000文で`j`とは独立にデバッグ計測した結果は不一致0件だった(ただし一般に
保証されているわけではない)。**`usbd_pack`は変換時に全文脈ノードを舐めて
`restaurant::n == (そのノードがDA上で辿られた深さ)`の一致を必ずassertし、
不一致が1件でもあれば変換を中断してエラー終了すること**(Phase 1が依存する
唯一の正当性前提をここで保証する)。深さの特定は、DA上の各終端ノードを根から
辿って`_base[]`/`_check[]`をたどった遷移回数で求める(Phase 0の測定ツール
`/tmp/claude-1000/s/669747836741/scratchpad/phase0_measure.cc`は`restaurant.n`を信用する
実装だったが、今回は逆に`restaurant.n`の正しさそのものを検証するため、**DA traversalで
独立に深さを再計算して比較すること**。多バイト文字(CJK)はDA上で1文字が複数遷移に
分解されるため、`cs_search`と同じ`_traverse`の呼び出し単位で深さを数える
=「文字数」ではなく「`cs_search`が内部で`for (j=i; j>i-n; --j)`と回す1反復」を1深さとして数える)。

## 実装タスク

### 1. `lm/src/hpy.cc`の`_v`・`_discount`・`_strength`の保存形式を確認

`usbd_pack`は`.lm.nz`に加えて、`hpy::save()`が書く本体ファイル(`<model>.lm`、
`_n`/`_v`/discount配列/strength配列)も読む必要がある。`lm/src/hpy.cc`の545〜562行目
(`hpy::save`)のバイト順をそのまま踏襲して読むこと(`lm/`は変更しないが、
このフォーマットを読むコードは`sb/`側の新規ファイルに書く)。

### 2. 新規: `sb/include/frozen_restaurant.h`

`dt::sda<V>`にそのまま載せられる新しい値型を定義する。

```cpp
#ifndef NPBNLP_FROZEN_RESTAURANT_H
#define NPBNLP_FROZEN_RESTAURANT_H
#include<vector>
#include<algorithm>
#include<cstdio>
namespace npbnlp {
    class frozen_restaurant {
        public:
            frozen_restaurant():n(-1),A(0),D(1) {}
            int n;                                  // このノードの深さ(診断・assert用。推論では不使用)
            double A;                                // 事前計算済み backoff係数(strength[j]+discount[j]*t_u)
            double D;                                // 事前計算済み 分母(strength[j]+c_u)
            std::vector<std::pair<unsigned int,double> > items; // word_id昇順ソート、(word_id, v_w)
            // v_w = c_w - discount[j]*t_w を1語につき1個保持。線形/二分探索で引く。
            double v(unsigned int key) const {
                auto it = std::lower_bound(items.begin(), items.end(), key,
                    [](const std::pair<unsigned int,double>& e, unsigned int k){ return e.first < k; });
                if (it != items.end() && it->first == key)
                    return it->second;
                return 0.0; // ヒットなし = v_w=0(backoff項のみ)
            }
            static void key_writer(unsigned int& c, FILE *fp) { fwrite(&c, sizeof(unsigned int), 1, fp); }
            static void key_reader(unsigned int& c, FILE *fp) { fread(&c, sizeof(unsigned int), 1, fp); }
            static void val_writer(frozen_restaurant& r, FILE *fp) {
                fwrite(&r.n, sizeof(int), 1, fp);
                fwrite(&r.A, sizeof(double), 1, fp);
                fwrite(&r.D, sizeof(double), 1, fp);
                int size = (int)r.items.size();
                fwrite(&size, sizeof(int), 1, fp);
                for (auto& kv : r.items) {
                    fwrite(&kv.first, sizeof(unsigned int), 1, fp);
                    fwrite(&kv.second, sizeof(double), 1, fp);
                }
            }
            static void val_reader(frozen_restaurant& r, FILE *fp) {
                fread(&r.n, sizeof(int), 1, fp);
                fread(&r.A, sizeof(double), 1, fp);
                fread(&r.D, sizeof(double), 1, fp);
                int size = 0;
                fread(&size, sizeof(int), 1, fp);
                r.items.resize(size);
                for (auto i = 0; i < size; ++i) {
                    fread(&r.items[i].first, sizeof(unsigned int), 1, fp);
                    fread(&r.items[i].second, sizeof(double), 1, fp);
                }
            }
    };
}
#endif
```

(↑ 実装の出発点として渡す疑似コード。実際のビルドで通る形に調整してよいが、
**`val_writer`/`val_reader`/`key_writer`/`key_reader`という静的関数名とシグネチャは
`dt::sda<V>::save`/`load`が要求する形に厳密に合わせること** — 既存の
`lm/include/hpy.h`内`restaurant::val_writer`等と同じパターンを手本にする。)

### 3. 新規: `sb/include/frozen_lm.h` / `sb/src/frozen_lm.cc`

`lm/include/dalm.h`の純粋仮想インターフェースを実装する新クラス。

```cpp
class frozen_lm : public dalm {
    public:
        frozen_lm(int n);
        double lp(word& w) override;
        double lp(sentence& s) override;
        double lp(word& w, int i) override;
        double lp(sentence& s, int i) override;
        double lp(std::vector<int>& k, int i);       // dalmには無いがhpyにはある。要確認(§5参照)
        bool add(word& w) override { throw "frozen_lm is inference-only: add() unsupported"; }
        bool add(sentence& s) override { throw "frozen_lm is inference-only: add() unsupported"; }
        bool remove(word& w) override { throw "frozen_lm is inference-only: remove() unsupported"; }
        bool remove(sentence& s) override { throw "frozen_lm is inference-only: remove() unsupported"; }
        void estimate(int iter) override { throw "frozen_lm is inference-only: estimate() unsupported"; }
        int save(const char *file) override { throw "frozen_lm is inference-only: save() unsupported"; }
        int load(const char *file, bool infer_only = false) override; // infer_onlyは無視してよい(常にcompact)
        void set_base(dalm *base) override { /* usbd_lの文字n-gramモデルはset_base未使用。no-opでよいが呼ばれたらthrow推奨 */ }
    protected:
        int _n;
        int _v;                                       // 基底測度の語彙数(hpy::_vと同じ意味、.lmファイルから読む)
        std::shared_ptr<sda<frozen_restaurant> > _nz;
        double _lp(word& w, int i, int n);
        double _lp(sentence& s, int i, int n);
};
```

`_lp`の実装は`lm/src/hpy.cc`の637〜662行目(§「数学的背景」の擬似コード)と**完全に同一の
制御フロー**で、`b`/`d`/`p`の計算だけを`r.A`/`r.D`/`r.v(key)`の読み出しに置き換える。

```cpp
double frozen_lm::_lp(word& w, int i, int n) {
    double lp = -log((double)_v);
    if (n == 0) return lp;
    auto z = _nz->cs_search(w, i-1, n-1);
    for (size_t j = 0; j < z.size(); ++j) {
        auto& r = _nz->val(z[j].second);
        lp += log(r.A) - log(r.D);
        double v = r.v(w[i]);
        if (v > 0.0)
            lp = math::lse(lp, log(v) - log(r.D));
    }
    return lp;
}
```

`lp(word&, int i)`等の薄いオーバーロードは`hpy::lp`(505〜539行目)と同じ委譲パターンで書く。

### 4. 新規: `sb/src/usbd_pack.cc`(変換ツール、スタンドアロンmain)

- 引数: `usbd_pack <入力.model> <出力.frozen>`(`<入力.model>`は`usbd_l::save`が書いた
  本体ファイル。`<入力.model>.lm`と`<入力.model>.lm.nz`も同じディレクトリに存在する前提)
- 処理:
  1. `<入力.model>`を読み、`_n`/`_A..._F`/`_general_prior`/`_cr_prior`/`_pnc_prior`/`_punc`を
     そのまま`<出力.frozen>`にコピーする(`usbd_l::save`と同じバイト列、変更不要)。
     これにより`usbd_infer`側は`usbd_l::load`を**無変更で再利用**できる
     (`_lm->load()`の呼び出し先だけ`frozen_lm::load`に差し替わる)。
  2. `<入力.model>.lm`を読み、`_n`(二重チェック)・`_v`・`discount[]`・`strength[]`を得る。
  3. `<入力.model>.lm.nz`を`dt::sda<restaurant>`として素直に`load`する
     (**Phase 0のように自前fread実装はしない**。今回はピークRSSが変換時だけ一時的に
     増えてもよい——既存21GB規模のロードで足りる。ピークRSS実測は検証項目に残す)。
  4. ロードした`sda<restaurant>`の全ノードを舐め、各ノードについて:
     - DA traversalで独立に深さを再計算し、`restaurant.n`と一致することをassert
       (不一致なら`cerr`に詳細を出して`exit(1)`)
     - `A = strength[j]+discount[j]*r.table`, `D = strength[j]+r.customer`
       (`j`はそのノードの深さ、上記assertを通った後の値を使う)
     - 各`arrangements`エントリについて`v = cuk - discount[j]*tuk`を計算し
       `frozen_restaurant::items`へ`(word_id, v)`として追加、**word_id昇順でソート**
     - 消去済みノード(`sda::is_erased(id)`、`restaurant.n<0`)は**frozen側にも同じidで
       「空」のプレースホルダとして残す**(DAの`base`/`check`はidの位置関係に依存するため、
       詰めて再配置してはいけない。`dt::sda<V>::save`が内部で`_erased`集合を書き出す
       仕組みをそのまま使えば、呼び出し側は何もしなくてよい——`da2.h`の`save`実装を確認し、
       erasedなidに対して`func1`コールバックが呼ばれない設計なら、そのまま踏襲でよい)
  5. 新しい`sda<frozen_restaurant>`を構築し`<出力.frozen>.lm.nz`として`save`
     (`frozen_restaurant::val_writer`/`key_writer`を渡す)。
  6. `<出力.frozen>.lm`に`_n`・`_v`を書く(discount/strengthはもう不要、書かない)。
- 完了したら、変換前後のノード数・項目数・assert違反件数0・所要時間・ピークRSSを
  標準エラーに出力する(測定ログとして残す)。

### 5. 要確認: `lm/include/dalm.h`に`lp(vector<int>&, int)`が無い

`hpy`クラスは`dalm`に無い`lp(std::vector<int>&, int)`オーバーロードを独自に持つ
(`lm/include/hpy.h`141〜142行目)。`usbd_l`/`usbd_w`がこのオーバーロードを実際に
呼んでいるか`grep -n "lp(.*vector<int>" sb/src/*.cc`で確認し、

- 呼ばれていなければ`frozen_lm`に実装不要(`dalm`の範囲だけで足りる)
- 呼ばれていれば`frozen_lm`にも同じシグネチャで追加する(`dalm`の仮想関数ではないので
  これは`usbd_l`側がポリモーフィックに呼べない——もし使われているなら設計を再検討し、
  先に司令塔(Claude側)に報告すること。**この項目は実装着手前に必ず確認し、
  結果をコミットメッセージかPR説明に明記する**)

### 6. `sb/include/usbd.h`に1行追加

```cpp
enum class smoothing {
    kn,
    hpy,
    frozen   // ← 追加。既存のkn/hppyの並び・値は変更しない
};
```

### 7. `sb/src/usbd_l.cc`のコンストラクタに1ケース追加

```cpp
switch (s) {
    case smoothing::kn:
        _lm = shared_ptr<dalm>(new kn(_n));
        break;
    case smoothing::hpy:
        _lm = shared_ptr<dalm>(new hpy(_n));
        break;
    case smoothing::frozen:                       // ← 追加
        _lm = shared_ptr<dalm>(new frozen_lm(_n)); // ← 追加
        break;                                      // ← 追加
    default:
        break;
}
```

`#include"frozen_lm.h"`を`usbd_l.cc`の先頭に追加する以外、**この関数の他の行・
他の関数は一切変更しない**。`usbd_l::load()`(706〜744行目)は`_lm->load(lm.c_str(), infer_only)`
という仮想呼び出し1箇所しか`_lm`に触れないので、**無変更のまま`frozen_lm::load`に
正しくディスパッチされる**(ここが本WOの核心: 既存コードを守りながら新しい
バックエンドを挿せる理由)。

### 8. 新規: `sb/src/usbd_infer_main.cc`

`sb/src/usbd_main.cc`の`--parse`分岐だけを抜き出した薄いmain。
`bd_wrap`は経由せず、`usbd_l`を直接`smoothing::frozen`で構築して`load`/`parse`を呼ぶ
(`bd_wrap::create`のswitchに`frozen`ケースを足すかどうかは実装者の判断でよいが、
足す場合も**既存の`kn`/`hpy`分岐は無変更**であること)。
引数は`usbd --parse`と同じ形式(`--model`で凍結フォーマットのパスを受け取る、
`--sequence_type letter`固定でよい、`--threads`は対応しなくてよい)。

### 9. `sb/src/CMakeLists.txt`に追記

```cmake
add_executable(usbd_pack usbd_pack.cc usbd.cc usbd_l.cc usbd_w.cc)
add_executable(usbd_infer usbd_infer_main.cc usbd.cc usbd_l.cc usbd_w.cc)
# 既存usbd/sbターゲットの行は一切変更しない。リンクライブラリはusbdターゲットと同じ
# (OpenMP::OpenMP_CXX io rd lm icuuc ${Boost_LIBRARIES})をusbd_pack/usbd_inferにも設定する。
```

## 受け入れ基準(すべて満たすまでマージしない)

1. **既存`make usbd`の挙動が完全に不変**: 本WO適用前後で`usbd --train`/`--parse`の
   出力がbit-exactで一致すること(zh championモデルで実際に`--parse`を回して確認)。
2. **ビルド**: `make usbd_pack usbd_infer`が警告なく通る。`ctest`(既存9件)が全件pass。
3. **変換の正当性**: `usbd_pack`がzh championモデル(`exp_cjk_sbd/cov_rerun/runs_hyperprior_fix/
   zh_cov_aug3_emoff_fix/out.model`)を変換する際、depth-assertの不一致が0件であること。
   不一致が1件でもあれば**実装を止めて司令塔に報告**(これはPhase 0が「zhの2000文では
   0件だった」と確認した前提の一般化であり、全文脈(35M件)に対する全数検査になる —
   ここで初めて真に決着する)。
4. **推論結果のbit-exact一致**: 同一のzh評価データに対し、`usbd --parse`(元モデル)と
   `usbd_infer --parse`(変換後モデル)の出力する境界位置が**完全一致**すること。
   1文字でもズレがあれば不合格。
5. **メモリ・速度の実測**: `usbd_pack`実行時のピークRSS、`usbd_infer --parse`実行時の
   ピークRSS(目標: 現行21GBから大幅減、具体的な目標値は測定後にユーザーと相談)、
   変換後の`.frozen.lm.nz`ファイルサイズを報告する。

## 検証に使うデータ・モデル

- モデル: `exp_cjk_sbd/cov_rerun/runs_hyperprior_fix/zh_cov_aug3_emoff_fix/out.model`
  (6.6GB `.lm.nz`、n=6)
- 評価データ: `archive/sbd-data/bsky_zh_cov_test.un`(2000文、既存の動作確認で使用済み)
- 比較コマンド例:
  ```
  sb/src/usbd --parse archive/sbd-data/bsky_zh_cov_test.un --sequence_type letter \
      --model exp_cjk_sbd/cov_rerun/runs_hyperprior_fix/zh_cov_aug3_emoff_fix/out.model \
      --threads 1 > /tmp/baseline.out
  sb/src/usbd_pack exp_cjk_sbd/cov_rerun/runs_hyperprior_fix/zh_cov_aug3_emoff_fix/out.model \
      /tmp/zh_champion.frozen
  sb/src/usbd_infer --parse archive/sbd-data/bsky_zh_cov_test.un --sequence_type letter \
      --model /tmp/zh_champion.frozen > /tmp/frozen.out
  diff /tmp/baseline.out /tmp/frozen.out   # 差分ゼロが合格基準
  ```
  (実際の`usbd --parse`の出力形式・終了コードは`sb/src/usbd_main.cc`を見て確認すること)

## ビルド・テストコマンド(codexへの指示用)

```
cd /mnt/d/Work/build/npbnlp
cmake -DCMAKE_CXX_COMPILER=g++ .
make usbd usbd_pack usbd_infer -j4
ctest --output-on-failure
```

ICUパスは明示不要(このマシンではシステム既定の場所にある)。C++17。

## 備考

- `lm/`配下は一切変更しないこと。変更が必要だと感じた場合は実装を止めて司令塔に報告する
  (`[[avoid-lm-changes]]`、`[[no-lm-edits-even-in-ablations]]`)。
- `arrangement::val_reader_compact`/`restaurant::val_reader_compact`(`lm/include/hpy.h`)は
  既存の別最適化(RAM only、`.lm.nz`フォーマット自体は不変)であり、本WOとは独立。
  `usbd_pack`が`sda<restaurant>::load`する際にどちらのreaderを使うかは、変換時だけ
  動けばよいので`val_reader_compact`(RSS節約)を使ってよい。
