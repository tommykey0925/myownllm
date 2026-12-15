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
プログラム自体の大きさがこの数で決まる。70B(700億)個使われてたりする

数字は大概浮動小数点16bit の大きさ(float型)が使われる

つまり、140GB の RAM が必要ということ。プログラム自体の大きさだから。
