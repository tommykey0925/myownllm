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

重みとは、LLMが次の文字を予測するのに使う数字のこと。モデルによっては、こうした数字が700億個も使われていたりする。

モデルの規模は、重みなどのパラメータの数で表す。70Bは700億個という意味。

重みの保存には、16ビットの浮動小数点数（FP16やBF16）がよく使われる。1個あたり2バイトなので、70Bなら重みだけで約140GBになる。
