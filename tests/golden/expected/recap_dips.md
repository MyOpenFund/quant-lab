**On AAA. Buy when the price is above its 50-day average, and the 2-day RSI of the price is below 20. On a day when the buy condition is not true, leave the position when the 2-day RSI of the price is above 70. Keep the position until then, 20 sessions at most after the last signal.**

|  | Choice | Decided by |
|---|---|---|
| Signal | long_when: `close > average(close, 50) and rsi(2) < 20`; exit_when: `rsi(2) > 70` | you |
| Positions | 100 % of the money, bought, else cash | you (share of the money: default) |
| Instruments | AAA | you |
| Period | 2014-03-14 to 2017-12-29 (3.8 years) | default |
| Trades | every session, decided at the close (16:00 New York on a regular day), done at the next session's close | you (time: default) |
| Costs and cash | 0.05 % of each trade; cash earns nothing | default |
| The question | does it make money, more than cash? | default |
| Compared with | cash; or, when the rule holds more than 20 % of the money on average, the same instrument held all the time at that average; a gain under 1 % a year counts as nothing useful; shown beside: holding the same instrument all the time | default |
| Economic reason | none given | – |
| You will see | return a year, volatility | default |
| Try | 1st of this idea | – |

Prices: your file, 2014-01-02 to 2017-12-29.

Shuffle test (the same positions moved in time, to see whether luck does as well): not run; it needs about 8 years here, so lucky timing cannot be ruled out.

Time to run: about 1 minute.

To be told apart from luck, over 3.8 years and 1 try: a Sharpe ratio of about 0.86 (gain a year divided by its volatility).

- The file does not say when each price became known: each counts from that day's close.
- Dividends are not in the file: returns leave them out unless the prices are already adjusted.
- Splits are not in the file: a split reads as a fall unless the prices are already adjusted.
- The test starts on 2014-03-14, the first day the signal can be computed: prices start on 2014-01-02 and it needs 50 of them. It ends on 2017-12-29, the last day of prices.
- The ledger of tries is empty: if tries were made elsewhere, or in a session whose files are gone, they are not counted.

Ask for the details to see every setting.

Does this look right? Shall I run it? (yes / no)
