Hyumanoid body / contact & mass info (quick guide)

このプロジェクトではロボット表現に USD アセット (`assets/G1_spherical_feet/G1_spherical_feet.usd`) を使用しており、URDF ファイルは同梱されていません。ロボットの質量（慣性）や足の摩擦は USD 側のアセットとロボット設定で管理されています。

重要参照先:
- アセット (USD): [projects/g1_spherical_feet/assets/G1_spherical_feet/G1_spherical_feet.usd](projects/g1_spherical_feet/assets/G1_spherical_feet/G1_spherical_feet.usd)
- ロボット設定: [projects/g1_spherical_feet/source/g1_spherical_feet/g1_spherical_feet/robots/g1_spherical_feet.py](projects/g1_spherical_feet/source/g1_spherical_feet/g1_spherical_feet/robots/g1_spherical_feet.py)
  - ここに `spawn.articulation_props` / `rigid_props` / `actuators` の `stiffness` / `damping` / `effort_limit_sim` 等が記載されています（軸剛性やダンピングなどのチューニング値）。

各パーツの質量（重さ）を確認する方法:
- 最も確実なのは USD を `usdview`（Pixar USD のビューア）で開き、対象リンク（prim）の属性に `mass` / `inertia` に相当するフィールドがあるか確認すること。
- USD がテキスト形式なら `grep -i "mass\|inertia" assets/G1_spherical_feet/G1_spherical_feet.usd` で検索できます。
- USD 内に慣性が無い場合、慣性はシミュレータ側（Articulation/actor 作成時）で設定されることがあります。`spawn.rigid_props` や環境の初期化コードを確認してください。

足（ローラー）の摩擦を確認する方法:
- 摩擦係数は通常 USD の物理マテリアル（または `rigid_props`）に設定されています。`usdview` で該当のフット prim を選び、マテリアルや物理プロパティを確認してください。
- テキスト検索で `friction` や `restitution` を探すことも有効です。

接触センサと報酬での参照:
- 報酬や判定で参照される接触センサは `contact_forces` という名前で使われます（`flat_env_cfg.py` 内で参照されます）。

今できること（私が手伝えること）:
- あなたのローカル環境で `usdview` が使えるなら、どの prim を見てほしいか指示をください。私が探し方と具体的な属性名を案内します。
- USD を解析して主要リンクごとの質量一覧を自動で抽出するスクリプトを作成できます（ただし `pxr` バインディングがローカルに必要です）。
- 摩擦値を抽出して要約する小スクリプトを作成できます（同じく `pxr` が必要）。

備考: URDF は不要とのことなので、変換スクリプトは削除しました。必要になれば再作成します。
