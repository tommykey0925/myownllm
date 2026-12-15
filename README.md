```python
# while True:
for step in range(cfg.max_iters):  # train.py

    # 予測 = LLM(入力, 重み)
    _, loss = model(xb, yb)  # train.py（予測と誤差をまとめて計算）

    # 誤差 = 正解と比較(予測, 正解)
    # model.py 内で実行
    # loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))

    # 傾き = 微分(誤差, 重み)
    optimizer.zero_grad(set_to_none=True)  # train.py（前回の傾きをクリア）
    loss.backward()  # train.py

    # 重み = 重み - 学習率 * 傾き
    optimizer.step()  # train.py（実際は AdamW で更新）
```

学習結果とは重みの数値のこと。重みが次の文字の確率を決めるから。
