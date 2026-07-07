# Bitcoin Market Sentiment vs Trader Performance Analysis

PrimeTrade.ai Round-0 Data Science Assignment

## Objective
Explore the relationship between Bitcoin market sentiment (Fear & Greed Index) 
and trader performance/behavior using historical Hyperliquid trade data.

## Data
- `fear_greed_index.csv` — daily Bitcoin sentiment classification
- `historical_data.csv` — 211,224 Hyperliquid trade records
- 184,263 trades matched to a sentiment label after merging on date

## How to run
```bash
pip install pandas numpy scipy matplotlib seaborn
python sentiment_analysis.py
```

## Key Findings
1. Win rate increases with greed: 31.7% (Neutral) → 49.0% (Extreme Greed)
2. Per-trade profit peaks in Greed ($87.89 avg), not Extreme Greed ($25.42 avg)
3. Fear drove the most total profit ($6.7M) purely on trade volume (63% of all trades)
4. Long positioning is bimodal — highest in Fear (55.6%) AND Extreme Greed (53.9%), 
   lowest in Greed/Neutral — traders go long on both panic and euphoria
5. Correlation between sentiment and individual trade PnL is near-zero (r=0.0092), 
   but ANOVA confirms group-level averages differ significantly (p<0.0001) — 
   sentiment shifts aggregate behavior without predicting individual outcomes

Full analysis in `report.md`.

## Output
![Sentiment Analysis Charts](sentiment_analysis.png)