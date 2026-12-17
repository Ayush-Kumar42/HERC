# data/

Input data is **not committed**. Put the price file here:

`data/merged_crypto_data.csv`: Binance spot klines, one row per coin and bar. Required columns:

| Column | Meaning |
|---|---|
| `Open Time` | bar timestamp (parsed as a date) |
| `cryptocoin` | pair symbol, e.g. `XRPJPY` |
| `Close` | close price |

Other kline columns (`Open`, `High`, `Low`, `Volume`, `Quote Asset Volume`, ...) are carried
through to the exported datasets. The original study uses 30 JPY/TRY pairs on 15-minute bars,
2024-01-01 → 2025-07-29 (1.23 M rows).

Another file or column names can be used through the config: `prices_file`, `time_column`,
`asset_column`, `price_column`.
