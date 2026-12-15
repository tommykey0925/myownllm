```python
while True:
# train.py  for step in range(cfg.max_iters):

    予測 = LLM(入力, 重み)
    # train.py  _, loss = model(xb, yb)

    誤差 = 正解と比較(予測, 正解)
    # model.py  loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))

    傾き = 微分(誤差, 重み)
    # train.py  optimizer.zero_grad(set_to_none=True)
    # train.py  loss.backward()

    重み = 重み - 学習率 * 傾き
    # train.py  optimizer.step()  (AdamW)
```

学習結果とは重みの数値のこと。重みが次の文字の確率を決めるから。

## 重みとは

重みとはLLMで次の文字を予測するのに使う数字。数字自体の数が大量にある。  
LLMのプログラムを実行するとき、この数字が70B（700億）個使われてたりする。

数字は大概浮動小数点16bit の大きさ(float型)が使われる

```plaintext
16bit = 2バイト
2バイト × 70B（700億個）= 1,400億バイト = 140GB
```

つまり、この70BのLLMを16bitのままCPUで実行する場合、重みだけで約140GBのRAMを使う。計算用のメモリも別に必要になる。

## 量子化とは

メモリが足りなくてLLMを実行できないとき、量子化すると必要なメモリを減らせる。

量子化とは、16bit の数字で重みを表してるのを、8bit 整数（INT8）とか 4bit 整数（INT4）で表すこと。

なるべく性能が落ちないように、重みの範囲に合わせて倍率を決める。

例えば FP16 → INT8（-128〜127）で、倍率を100とすると、

```plaintext
元の重み     ×100して四捨五入
 0.382   →    38
-1.245   →  -125
 0.008   →     1
```

右側の整数で重みを保持して、倍率の100もまとめて覚えておく。例えば 38 ÷ 100 = 0.38 で、元の 0.382 に近い値に戻せる。

こうすると、LLMの実行時に重みが使うメモリが 140GB から 70GB に減る。

```plaintext
8bit = 1バイト
1バイト × 70B（700億個）= 700億バイト = 70GB
```

※ 倍率の保存や計算に使うメモリは別。
