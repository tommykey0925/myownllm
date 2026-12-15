## 学習

```python
while True:
# train.py  for step in range(cfg.max_iters):

    点数一覧 = LLM(入力, 重み)
    # train.py  _, loss = model(xb, yb)

    誤差 = 正解と比較(点数一覧, 正解)
    # model.py  loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))

    # 傾きは重みを1変えたときに誤差がどれだけ変わるか
    傾き = 微分(誤差, 重み)
    # train.py  optimizer.zero_grad(set_to_none=True)
    # train.py  loss.backward()

    # 学習率とは、傾きに掛ける倍率。
    # 傾きをそのまま引くと重みが変わりすぎて、かえって誤差が増えることがある。
    重み = 重み - 学習率 * 傾き
    # train.py  optimizer.step()
```

[「猫」の次の1文字を予測する例（整数だけで計算）](example.md)

学習結果とは重みの数値のこと。重みが次の文字の確率を決めるから。

## 推論

```python
点数一覧 = LLM(入力, 重み)
次の文字 = 選択(点数一覧)
```

この例では、点数が一番高い文字を選ぶ。

## 重みとは

重みとは、LLMが次の文字を予測するのに使う数字。

70BのLLMには、この数字が700億個ある。大概1個16bitのfloat型

```plaintext
16bit = 2バイト
2バイト × 70B（700億個）= 1,400億バイト = 140GB
```

つまり、このLLMを実行するには、重みだけで約140GBのRAMが必要。

## 量子化とは

メモリが足りなくてLLMを実行できないとき、量子化すると必要なメモリを減らせる。

量子化とは、16bit の数字で重みを表してるのを、8bit 整数（INT8）とか 4bit 整数（INT4）で表すこと。

なるべく性能が落ちないように以下のようにする

例えば FP16 → INT8（-128〜127）で、倍率を100とすると、

```plaintext
元の重み     ×100して四捨五入
 0.382   →    38
-1.245   →  -125
 0.008   →     1
```

右側の整数で重みを保存すると、必要なメモリが140GBから70GBに減る。

```plaintext
8bit = 1バイト
1バイト × 70B（700億個）= 700億バイト = 70GB
```
