# Data Registry (データの台帳) — 何のデータがあり、どこで使ったか

- 最終更新: 2026-11-08 (版 2、PROP-133 段 0 の K0 = roles_v2。版 1 = PROP-134 段 4。版 0 = 2026-11-07 司令、データの地図 11-07 と監査 `p134-audit-a`〜`c` から作成)
- 対になる文書: **評価プロトコル** (`docs/eval-protocol.md`) — どのデータで、どの条件の性能を測るか
- 構造の単位の台帳 (機械用): `data/processed/splits/roles_v2/` (PROP-133 の段 0 の K0、`p133-roles2`、git 外、凍結。roles_v1 から FC1 の C2b を 70 構造足した版。版は `casmi.roles.ROLES_VERSION` で決める) / `roles_v1/` (PROP-134 の段 0、`p134-roles`、凍結)。この文書はその要約と、データ源・部品の単位の記録を持つ

## 0. 更新の決まり

施策 (PROP) が次のどれかを変えるときは、同じ branch でこの文書を更新する。評価の組・判定の線を変えるときは、評価プロトコルも更新する。

| 変えるもの | 更新する節 |
|---|---|
| データ源を足す・やめる (外部データ、train の未使用の部分を使い始める) | §1 (外部データは先に `docs/reference/external-data-licenses.md` に登録) |
| 部品の学習データ・除外の規則を変える (前段の部品・engine 1・並べ替えのモデル) | §2 |
| 構造の役割 (練習問題・開発の評価・最終確認・前段の学習だけ) を変える、取り分けを足す | §3 と roles の版 |
| 評価の組を足す・引退させる | §4 と評価プロトコル |
| 上の行のファイルを作る・作り直す (学習の重み・評価の組の表・分割・提出物の束) | §5 (`scripts/data_registry.py add` / `refresh`) |

**機械の検査** (`scripts/prop_lint.py`、PROP-134 以降): PROP doc の §0 の「データ・評価の変更」の行に「なし」か、更新する文書の名前 (「Data Registry」「評価プロトコル」) を書く。閉じるとき (`wt_merge.sh`) に、名前を書いた文書が branch で変わっていなければ止まる。評価・データの定義のファイル (`src/casmi/lanes.py`・`src/casmi/judge.py`・`scripts/make_split.py`・`scripts/eval_panels.py`・外部データのライセンス表) を変えたのに「なし」と書いても止まる。

閉じるときは、§5 に登録したファイルが branch の台帳の hash のままかも照合する。食い違えば止まる (`wt_merge.sh`)。

各節の末尾に「変更履歴」を 1 行ずつ足す (日付・PROP・何を変えたか)。

## 1. データ源

| データ | 規模 | ライセンス | 区分 | 使っている所 | 足した施策 |
|---|---|---|---|---|---|
| train (11 library) | 約 250 万スペクトル / 約 27.5 万構造 | コンペ (競技内で使用可) | 使用中 | 前段の部品の学習・候補・照合の library・練習問題 (H)・評価の組 (J) | PROP-001 |
| enveda-np-examples (train の中) | 1,184 スペクトル / 250 構造 | 同上 | 使用中 | 天然物の評価の組 3 つ (jnp_c1・J-c1np・J-np(c2))。test に最も近い。PROP-137: EV1.C1 の 241 構造を C の学習に (交差の測り = 割り 5 通り × 2 本 `cross_only` / 切り替えの規則が通れば提出用の C `final_train`、封印の例外は評価プロトコル §2.4) | PROP-001・PROP-137 |
| train の天然物型の残り | 12,152 構造 | 同上 | 一部を使用 | HOLDX の練習問題 7,006 構造 (roles_v1 の sim、PROP-133 が使う上限、enveda-180 の 2,244 は別)・EV1 の C1 250 と補い 520・FC1。**PROP-146 (記録、done-tie)**: EV1.C1 の未使用の天然物 250 (source `dev_np_c1`、使える問い 248) を np の 241 と合わせた 491 で、交差の測りの C の学習にだけ使った (K5-split の割り 2 × 5 本 × 2 腕、`cross_only`、評価プロトコル §2.4 の記録)。本番の C は切り替えず、EV1.C1 の評価の役割・取り分けは変えない。HOLDX の C2 の 4,075 問い (C2a 2,885・C2b 1,190) は PROP-135 の提出の δ (腕 C_a、H 1,137 と合わせ 5,212 問い、Dataset `casmi26-p135-c`) の学習に。PROP-147 (B の C) の学習に、同じ 4,075 問いを R_m の注入の 155 列の表 (`p147/feat_r/hx`) で (段 1 の B1)。B1e・B1all・段 2 の B2e・B3 は記述の腕として enveda-180 の C2b・C1 も | PROP-134 |
| GLACIER の擬似 spectrum (PS、PROP-140) | 422,657 構造 × 2 CE = 845,314 本 | 自前の派生 (生成器 = 公式 GLACIER、構造 = COCONUT CC0、external-data-licenses の PROP-140 の行) | 試し (段 0) | Q_ps の学習 (指紋の予測器に混ぜる) | PROP-140 |
| train の enveda-180 の大半 | 約 18 万構造 (timsTOF の合成化合物) | 同上 | 前段の学習だけ (2,244 は HOLDX) | 前段の学習 (up1) | PROP-134 |
| train の timsTOF の印 (gnps の `instrument_type == ToF` の代理) の天然物 | 約 2.6 万行 | 同上 | 使用中 | 最終確認の組 FC1 712 構造 (封印)・HOLDX の印の COCONUT 10 | PROP-134 |
| MultiMS2 | 18,544 本 / 2,521 構造 | CC0 | 使用中 | 一般の化合物の評価の組 (MM2-A)・engine 1 の並べ方の学習 (MM2-B) | PROP-110 |
| MassBank の一部 | 116 構造 | 公開 | 使用中 | 評価の組 MB32 (MB116 の非ペプチド) | PROP-028 |
| Enveda-180 (Zenodo 版) | 1,572 構造 | 公開 | 使用中 | 評価の組 E180 | PROP-028 |
| COCONUT・PubChem・ChEBI・LIPID MAPS・PubChemLite | PubChem 約 9,100 万 | 各ライセンス (登録表) | 使用中 | 候補の DB | 各 PROP |
| DreaMS・GLACIER・ICEBERG の公開の重み | — | host が名指しで可 | 使用中 | 前段の部品の起点・特徴 | 各 PROP |
| 公開のスペクトルと構造の対の採点の重み (sanpier v1・Ahmed long) | — | 登録表 (Apache-2.0 表記 / other) | 検証のみ (提出物に入れない) | PROP-142 の gate 0 の採点 (`data/processed/p142/g0/mscore.parquet`) | PROP-142 |
| NIST 系・有償の library・学習コードの無い第三者の重み | — | 不可 | 使わない | — | — |

変更履歴:
- 2026-11-13 (PROP-143、新しい順の例外: main の追記と行が重ならないよう先頭に): §2 に提出用の C NP_full@R-fz (族 22 列は O の値) と θ の行を足した。学習の問いと外したものは δ_R の NP_full@R と同じで、新しいデータ源は無い
- 2026-11-12 (PROP-136、新しい順の例外: main の追記と行が重ならないよう先頭に): engine 1 の一式 R の測る版 R_m・提出用 R_s と、δ_R の C (NP_full@R)・θ を §2 に足した。δ の engine 1 は O から R_s に替わる (`submission-p136d-lb`、論点 12 の既定)
- 2026-11-14 (PROP-146 を閉じる、done-tie): §1 の天然物型の残りの行と §2 に、交差の測りだけの使い方を記録した。K5-split の割りの表 `data/processed/p146/k5_split.parquet` と台帳 `experiments/seal/p146_seal_registry.json` は §5 の機械の台帳に凍結で残す (`k5_split_p146`・`seal_p146`。`p146-s1` の evidence と重みの台帳がこの割りに依る)。提出用の C (NPU_full) と D_EV1^x の読み (§4) の下書きは、切り替えないので戻した
- 2026-11-13 (PROP-142 を閉じる): 検証のみの公開の重み 2 つ (sanpier v1・Ahmed long) を §1 に足した。gate 0 の後に見送ったので、提出物・学習には入らない
- 2026-11-07 版 0 (司令)
- 2026-11-08 版 1 (PROP-134): train の未使用の部分を roles_v1 の役割に (HOLDX・EV1・FC1)
- 2026-11-09 (PROP-135): HOLDX の行の使っている所に、提出の δ (C_a) の学習の問いを足した。範囲・役割・取り分けは変えない
- 2026-11-11 (PROP-137 を閉じる): np-examples の行の使い方を確定。EV1.C1 の 241 構造は交差の測り (`cross_only`) と、切り替えの規則を満たした提出用の C (`final_train`、本番の δ の土台 NP_full+守り、LB 0.377) で C の学習に入る。役割・取り分けは変えない

## 2. 部品ごとの学習データ

| 部品 | 版 | 学習したもの | 外したもの | 提出物に入るか |
|---|---|---|---|---|
| 指紋の予測 (Q) | **評価用 up1** (4 net = seed 7・17 × single・merged、80k step、`q_up1`) | train − roles_v1 の外す行 (`spectra.excl`、121,666 行)。正例・decoy の pool から `excl_keys` (12,977 key) を外す | EV1・FC1 の C2 の構造の全行・C1 の問いと写し・練習問題 (H・HOLDX) の行。J-np の他の library・J-e180・J-alt の MSG の内は**戻した** | 入らない |
| 指紋の予測 (Q) | **Q_ps (PROP-140、試し)**: 段 0 は single s7・s17 を 40k (`p140/q_ps`)。段 1 で up1 の 4 net と提出用 full | up1 と同じ実測の行 (乱数の列も同じ) + PS の擬似 spectrum (GLACIER、`p140/pseudo/pp_ps.npz`、845k 行、装置の印 5、1 step に 64 本足す)。PS は train に居ない COCONUT の構造なので EV1・FC1・excl_keys と重なり 0 | up1 と同じ | 段 1 が通れば C の fz の列だけ (A・engine 1 は今の Q) |
| 指紋の予測 (Q) | 旧の評価用 all_q (凍結、診断の組だけ) | train の fold 0-4 | J と H の構造 | 入らない |
| 指紋の予測 (Q) | 提出用 qfull | train 全部 | — | 入る |
| スペクトルの表現 (own D) | **評価用 up1** (`own_d_up1`) / 旧 dft_v1 / 提出用 full | train − excl (学習 2,367,555 本) / train / train 全部 | excl の行・excl_keys を hold と pool_excl から / J と H の構造 / — | 提出用だけ |
| 断片の表 (fragnet) | **評価用 up1** (`fragnet_up1`) / jh (提出と旧の評価) | train − excl (行の除外 120,730 本) / train | excl_keys を正解・decoy・親・found から / J・H に加え E180・MB116・J-np の構造 (`p134-audit-a`) | jh だけ |
| engine 1 の並べ方 (9c′) | v5 (学び直さない) | 正例のある問い H 1,640 + J-e180 1,500 と MM2-B 1,180 問 | E180・MB116・J-np と key 一致・兄弟。EV1・FC1 の key ∩ 学習の問い = ∅ (K2) | 入る |
| 候補の再採点の頭 (H′) | **up1** (`a_out_up1`、4 seed、n_a 48・44・46・54) / 旧 4 seed | H の問い 1,371 (5 つに分けた交差)、特徴は up1 | — | 旧が入る |
| 並べ替えのモデル (δ) | **δ@up1** (`delta_up1`、16 seed、木 191) / PROP-128 の δ | H の 1,138 問 (C1 248・C2a 653・C2b 237)、特徴は up1 / H の 1,143 問 (参照あり 250・参照なし自前の候補 654・外の候補 239)、特徴は旧の評価用 | — | PROP-128 の δ が入る |
| engine 1 の一式 R の測る版 R_m (PROP-136) | 予測器 A_m・B_m・full_m・D_m・断片の表 tab_m・ranker_m (Ahmed の公開の学習コード (MIT) の recipe を自前の入力で) | train − roles_v1 の外す行 (up1 と同じ)。ranker の模擬の問いは roles_v2 の練習問題のうち構造ごと外した側から 5,350 構造 (`sim_m_queries.py`) | up1 と同じ行と key。**np-examples を模擬の問いに入れない** (EV1.C1) | 入らない (C の学習と採点の e1 の 126 列・守りの相手の測り) |
| engine 1 の一式 R の提出用 R_s (PROP-136) | 予測器 A (seed 7)・B (負例 95・seed 11)・full、全 train の A_f・B_f・D_f、表 tab_s、ranker_s | train 全部 (view は δ では全 train の版)。ranker の模擬の問いは Ahmed の recipe (np-examples 250・NP の library 3,000・合成 1,500・plusk 600 の構造、15.7k 問い) | Ahmed の fold の検証の組 | 入る (`casmi26-p136-rs`、11-12 から δ の engine 1) |
| 並べ替えのモデル δ_R (NP_full@R、PROP-136) | 16 seed (`final_train`、NB は s7〜s77 の 8 本・木 236)、155 列 | A′ の H 1,137 問い + np-examples の 241 構造の全部 (137 の NP_full と同じ問い)。**e1 の列は R_m** (np の行も、論点 4 の assert) | — | 入る (`casmi26-p136d-c`、LB 0.401) |
| 並べ替えのモデル NP_full@R-fz (PROP-143) | 16 seed (`final_train`、meta の prop PROP-143)、155 列。θ は同じ規則 (相手 R_m の H の OOF)、木の数と θ は `p143-s1/final_theta.json` | δ_R の NP_full@R と同じ問い (A′ の H 1,137 問い + np-examples の 241 構造の全部)。**e1 の列は R_m、ただし族 22 列 (fz・fp・掛け合わせ) は O の値** (`p134/feat`、Q_up1 4 本・QCtx)。本番の族は qfull の Q 4 本で作る | — | 段 2 で判定 (提出するなら NB に入る) |
| 並べ替えのモデル B の C (PROP-147、測る版) | NPX@R の交差 10 本 × 8 seed、155 列 (段 2 の B2 系は + stk・stka)。θ は同じ規則 | A の問い (A′ の H 1,137 + np の交差の半分) + HOLDX の NP の C2 4,075 (B1、`p147/feat_r/hx`)。hx の行は検証に入れず、割り k の学習から H の割り k の構造と key・塊・Tc ≥ 0.85 で当たる hx の構造を外す (`p147/fit_b/sib.json`)。段 2 の stk は学習の H・hx の行が B の割りの OOF の ranker_m_b{k} (`p147/e1w_b`)、np の行と予測の lane は全部の ranker_m (`p136/e1_up1_m`)。stka は e1_all の分子の中の z (`p147/e1all`) | — | 測る版は入らない (段 4 で全部の学習の版を別に) |
| engine 1 の並べ方の B の割りの OOF ranker_m_b{k} (PROP-147、測る版) | 5 割り × 4 本 (ranker_m と同じ recipe・引数、`scripts/p147/ranker_b.sh`) | R_m の模擬の群のうち B の割り k (H ∪ hx ∪ R_m の構造を塊 ∪ Tc ≥ 0.85 の連結で 5 つに、`p147/fit_b/b_split.parquet`) に居ない構造の群 (割りごとに 1,032〜1,119 構造を外す) | 割り k の構造と塊・Tc ≥ 0.85 で当たる模擬の構造 (残り 0 を assert) | 入らない (C の学習の行の点だけ) |
| 守りの閾値 θ (δ_R) | q50 = 2.2415 (相手 R_m) | H の OOF の gap の分位 | — | 入る |
| 並べ替えのモデル NPX5・NPUX5 (PROP-146、測りだけ) | 2 腕 × 割り 2 × fold 5 = 20 本 × 8 seed (`cross_only`、書き出せない、台帳 `p146_weights_added.jsonl` 160 行)、土台の C の作り (155 列、sha `dd0a1a9e…`) | A′ の H 1,137 問い + 491 の 4/5 (NPX5 は np だけ、NPUX5 は np と未使用) | 学ばない fold の 491・EV1 の C2・守り 3 つ (FC1 は封印のまま) | 入らない (done-tie) |
| 守りの閾値 θ | δ@up1 で q50 = 1.945 / 旧 1.954 | H の OOF の gap の分位 (選ぶ半分・読む半分) | — | 旧が入る |
| GLACIER・ICEBERG | 公式 (学び直さない) | MassSpecGym の train と val | — | 入る |
| GLACIER の付け替えの点 (PROP-139、派生物 `p139_n1gl`) | 公式の GLACIER (学び直さない)、入力だけ替える | — (学習なし)。[M+H]+ の無い陽イオンの分子 (N1p) の [M+NH4]+・[M−H2O+H]+ を [M+H]+ に付け替えた proxy を cell 24 の N1 の塊 (sha 80875597) で採点、候補は p134/smi。EV1・H・h_c1・守り 3 つの 9 lane と模擬の N1p (ev1_sim・h_sim) の 2 lane | — | 判定 (`p139-s2`) だけ。提出物は段 3 の NB で同じ関数を回す (入るかは未定) |

評価の組を回す前段の版: **v3 (PROP-134 の後) は EV1・守り 3 つ・練習問題 H をすべて up1 で回す** (評価プロトコル v3 §2.1)。旧の 9 つの組は提出用の前段、J の組と練習問題の交差は旧の評価用の前段 (`p134-audit-a`) で、診断の組としてそのまま凍結した。

変更履歴:
- 2026-11-07 版 0 (司令)。fragnet の除外と 9c′ の正例の問いの数は監査で直した値
- 2026-11-08 版 1 (PROP-134): 評価用の束 up1 (Q・own D・fragnet・H′・δ@up1・θ) を足し、旧の評価用 (all_q・dft_v1・jh) を診断用に
- 2026-11-12 (PROP-139): 派生物 `p139_n1gl` (N1p の付け替えた proxy の GLACIER の点、`data/processed/p139/n1gl/`) を足した。C の学習データは変えない (主の腕 I は重みそのまま)
- 2026-11-15 (PROP-147): B の C (HOLDX の NP の C2 を C の学習に) と B の割りの OOF ranker_m_b{k} の行を足した。派生物 `p147/feat_r/hx`・`p147/e1w_b`・`p147/e1all` (施策の中間物、§5 には登録しない)

## 3. 構造の役割 (roles)

`roles_v1` (PROP-134 の段 0、`p134-rule` で規則を値の前に凍結 → `p134-roles`、凍結。sha: structs 0eb961109e466b55・excl_keys 7d4cf365c4665e71・spectra 3cb09389db6e64e1・learned 17d6985cd4ad6038、FC1 の key の一覧 sha256 2105f921…) は構造 274,184 ごとに key・元の SMILES・塊・候補 DB の有無・役割・外し方・使った履歴 (`used_sets`)・engine 1 の学習内か (`e1_learned`・`e1_sib`) を、spectrum ごとに外す理由 (`excl` = struct / query / copy) を持つ。層は場面ごとに `casmi.roles.layer_of` で導く。

| 役割 (`role`) | 構造 | 外し方 (`holdout`) | 中身 |
|---|---|---|---|
| 前段の学習だけ (`upstream`) | 260,661 | 外さない | 残りの train。J-e180・J-alt の MSG の内・J-np の他の library の行もここへ戻した |
| 練習問題 (`sim`) | 11,240 | 問いだけ 1,191 / 構造ごと 10,049 | H 1,990 (構造ごと) + HOLDX 9,250 (2 library 以上 2,946・1 library 3,300・印の COCONUT 10・C2a の補い 750・enveda-180 2,244)。HOLDX の C1 の候補は塊の crc32 % 2 で半分ずつ「問いだけ / 構造ごと」。PROP-133 が使う上限 |
| 開発の評価 (`dev`) = EV1 | 1,571 | C1 は問いだけ 491 / C2 は構造ごと 1,080 | C1 491・C2a 593・C2b 487 |
| 最終確認 (`final`) = FC1 | 712 (roles_v2 は 782) | C1 は問いだけ 556 / C2 は構造ごと 156 (roles_v2 は 226) | C1 556・C2a 123・C2b 33 (roles_v2 は 103)。封印 (`casmi.roles`) |
| 外部 | — | train の外 | MM2-A・MB32・E180 (守り) |

- **roles_v2** (PROP-133 論点 11 (i)、`p133-roles2`、凍結。sha: structs c03bfd6a41c751b3・excl_keys / spectra / learned は roles_v1 と同じ、FC1 の key の一覧 sha256 88d0dee4…): `roles_alloc.allocate(variant='F1')` の FC1 の pool の C2b 104 から roles_v1 の 33 を除いた 71 のうち、HOLDX (sim・struct、holdx_np1) に居た 70 構造を final (C2b) へ移した。残りの 1 構造は upstream (FC1 の塊の近傍で HOLDX から除かれ、前段 up1 が 1 行学んだ) なので移していない。移した構造に塊か Tc ≥ 0.85 で触れる HOLDX の 1 構造 (印の COCONUT、struct) に列 `q_excl = fc1_sib` (学習の問いから外す)。列 `moved_v2` が移した 70。前段の外す行・外す key・EV1 は roles_v1 と同じ (sha で照合) なので up1 は学び直さない。HOLDX は 9,250 → 9,180 構造 (学習の問いに使えるのは 9,179)
- 取り分けの順: FC1 (塊で無作為、層の優先 C2a > C1 > C2b) → EV1 の補い (HOLDX が選ばない部分から) → HOLDX (残りから)。FC1・EV1 の塊と直接の近傍の 1,101 構造と MM2-B と key 一致の 4 を HOLDX から除いた
- 封印の器: 前段の学習の入口は行の単位の `assert_upstream_sealed`、C・H′・9c′ の問いの集合は構造の単位の `assert_no_final` (評価プロトコル v3 §2.4)
- 使った履歴は `used_sets` の列 (`p134-audit-b` の 14,266 key・18 組が元)。FC1 を読んだら ledger id をここに足す

## 4. 評価の組の一覧 (中身の定義は評価プロトコル)

| 組 | 分子 | 層 | 用途 (v3) | 前段 | 登録 id |
|---|---|---|---|---|---|
| **EV1** | 1,571 | C1 491・C2a 593・C2b 487 | **主** (D_EV1) | up1 | `ev1_v1` (panel)・`delta_tab_up1` (表) |
| MM2-A | 1,180 | C1 | 守り | up1 | `delta_tab_up1` |
| MB32 | 32 | C2a | 守り | up1 | `delta_tab_up1` |
| E180 (400 + rest 1,172) | 1,572 | C2b・C3 | 守り | up1 | `delta_tab_up1` |
| **FC1** | 782 (v3 は 712) | C1 556・C2a 123・C2b 103 (v3 は 33) | **封印** (最終選定に 1 回) | up1 (候補・特徴は未作成) | `fc1_v2` (凍結、v4)・`fc1_v1` (v3) |
| 練習問題の交差 (H の OOF) | 1,955 + h_c1 262 | 3 層 | 見込みの登録・θ の選択 | up1 | `delta_tab_up1` |
| jnp_c1・J-c1np・J-c1x・J-np(c2)・tims300・J-alt・J-e180・MB116・旧の 9 lane | 250・250・501・250・300・1,500・1,500・116 | — | **診断** (旧の特徴のまま凍結) | 当時のまま | `jnp_c1`・`j_c1x`・`mb116`・`mm2a_feats` |

- **EV1 の近さの表** (`farband_tc_ev1`、PROP-138): EV1 の 1,571 分子ごとの近さ (正解構造と前段が学ぶ構造 = roles_v2 の役割 upstream 260,661 との ECFP4 r2・2048 bit の Tanimoto の最大、同じ key14 を除く)。評価の組は足さず、EV1 の中の層の読み (遠い帯 = 近さ < 0.70、評価プロトコル §4.0.3) に使う。塊は判定の器と同じ roles_v1 の cluster
- **EV1 の知名度の重みの表** (`zpopw_w_ev1`、2026-11-14 infra/zpopw): EV1 の 1,571 分子ごとの重み w。C2a・C2b の正解の pop (log1p #SID + log1p #PMID) の帯ごとに「目標の分布 / EV1 の分布」で、C1 と正解の pop が無い分子は 1。評価の組は足さず、D_EV1 に並べる知名度の重み直しの読み (評価プロトコル §4.0.4) に使う。内容の sha は `casmi.zpopw.SHA_W`

変更履歴:
- 2026-11-07 版 0 (司令)
- 2026-11-08 版 1 (PROP-134): 用途を 4 つ (主 EV1・守り 3・封印 FC1・診断) に並べ直し、全部 up1 で回す
- 2026-11-08 版 2 (PROP-133): FC1 を roles_v2 の 782 (C2b 103) に (評価プロトコル v4)
- 2026-11-11 版 3 (PROP-138): EV1 の近さの表 `farband_tc_ev1` を足した (評価の組は変えない、遠い帯の併記の材料)
- 2026-11-14 版 4 (infra/zpopw): EV1 の知名度の重みの表 `zpopw_w_ev1` を足した (評価の組は変えない、知名度の重み直しの併記の材料)

## 5. ファイルの対応

§1〜§4 の行が実際にどのファイルかは、機械用の台帳 `docs/reference/data-registry.yaml` に持つ。1 行が 1 つのファイルかディレクトリで、id・path・種類・節・作った script・PROP・sha256 (ディレクトリは中の全ファイルからまとめた値)・履歴を書く。外部の大きな DB は在るかだけを見る (`mode: exists`)。hash は手で書かず、次の命令で取る。

| すること | 命令 |
|---|---|
| 照合する | `scripts/run_limited.sh --cores 2 python3 scripts/data_registry.py check` (初回は train の 2.9 GB を読むので ~1 分、2 回目からは大きさと時刻の cache で ~15 秒) |
| 新しいファイルを登録する | `... data_registry.py add <id> <path> --kind {source,derived,split,eval,weights,bundle,external} --section §N --made-by '<script>' --prop PROP-NNN [--glob PAT] [--frozen]` |
| 意図して作り直した後 | `... data_registry.py refresh <id> --prop PROP-NNN --why '<理由>'` (凍結 `frozen` の行は拒む。新しい版を別の id で add する) |
| ある path がどの行か | `... data_registry.py where <path>` |

止まる場面: 閉じるとき (`wt_merge.sh`) に、branch の台帳と実物の hash が食い違う。意図しない上書き (既定の出力先が登録済みのファイルを書き換えた等) をここで見つける。

登録の範囲は、学習・評価・提出の判断に使う正本だけにする。施策の中間物 (`data/processed/pNNN/` の大半) は登録しない。

版 0 で登録した 19 行: train・可視の test (凍結)・採点 key・train のメタ表・前処理 pp_v1・split_v2 (凍結)・COCONUT の候補表・評価用の Q (all_q) と own D (dft_v1)・提出用の束 (v5 の資産、qfull・own D full・fragnet jh・9c′)・δ の重み (PROP-128)・練習問題 H の問い・jnp_c1・J-c1x・MB116・MM2-A の特徴・外部 3 つ (Enveda-180・MassBank・open_msms)。PROP-134 で 20 行を足した (`roles_v1`・`fc1_v1` は凍結、up1 の束 `q_up1`・`own_d_up1`・`fragnet_up1`・`derivation_up1`、EV1 の `ev1_v1`、表と中間の `qz_up1`・`feat117_up1`・`feat117_hc1raw`・`a_out_up1`・`smi_up1`・`feat120_up1`・`glice_up1`・`frag_up1`・`hfeat_up1`・`delta_tab_up1`・`e1w_up1`・`e1_up1_w`、重み `delta_up1`)。守りの組 (MM2-A・MB32・E180) は up1 の表 `delta_tab_up1` の lane として登録した。旧の J-alt・J-e180 の表と PROP-129・130 の δ は診断の組で作り直さないので登録しない (要確認: 旧の版の再現に要るなら司令が足す)。

変更履歴:
- 2026-11-07 版 0 (司令)。train の sha256 は配布の SHA256SUMS と一致を確認
- 2026-11-08 版 1 (PROP-134): 20 行を足した (段 0〜3)
- 2026-11-08 版 2 (PROP-133): roles_v2・fc1_v2 の 2 行を足した (段 0 の K0)
- 2026-11-11 版 3 (PROP-138): `farband_tc_ev1` (EV1 の近さの表、`scripts/p138/build_tc_table.py`) の 1 行を足した
- 2026-11-14 版 4 (infra/zpopw): `zpopw_w_ev1` (EV1 の知名度の重みの表、`scripts/zpopw/build_weights.py`) の 1 行を足した
- 2026-11-14 版 5 (PROP-146): K5-split の割りの表 `k5_split_p146` と封印の台帳 `seal_p146` の 2 行を足した (凍結、`p146-rule` の seal_registry_sha と同じ)
