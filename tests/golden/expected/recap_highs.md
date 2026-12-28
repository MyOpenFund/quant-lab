**On AAA. Buy when the price is at or above its 252-day high. Keep the position 20 sessions at most after the last signal.**

|  | Choice | Decided by |
|---|---|---|
| Signal | long_when: `close >= highest(close, 252)` | you |
| Positions | 100 % of the money, bought, else cash | you (share of the money: default) |
| Instruments | AAA | you |
| Period | 2014-12-31 to 2017-12-29 (3 years) | default |
| Trades | every session, decided at the close (16:00 New York on a regular day), done at the next session's close | you (time: default) |
| Costs and cash | 0.05 % of each trade; cash earns nothing | default |
| The question | does it make money, more than cash? | default |
| Compared with | cash; or, when the rule holds more than 20 % of the money on average, the same instrument held all the time at that average; a gain under 1 % a year counts as nothing useful; shown beside: holding the same instrument all the time | default |
| Economic reason | “People are slow to believe a rise.” | – |
| You will see | return a year, worst fall | you |
| Try | 1st of this idea | – |

Prices: your file, 2014-01-02 to 2017-12-29.

Shuffle test (the same positions moved in time, to see whether luck does as well): not run; it needs about 24 years here, so lucky timing cannot be ruled out.

Time to run: about 1 minute.

To be told apart from luck, over 3 years and 1 try: a Sharpe ratio of about 0.98 (gain a year divided by its volatility).

- The file does not say when each price became known: each counts from that day's close.
- Dividends are not in the file: returns leave them out unless the prices are already adjusted.
- Splits are not in the file: a split reads as a fall unless the prices are already adjusted.
- The test starts on 2014-12-31, the first day the signal can be computed: prices start on 2014-01-02 and it needs 252 of them. It ends on 2017-12-29, the last day of prices.
- The ledger of tries is empty: if tries were made elsewhere, or in a session whose files are gone, they are not counted.

Ask for the details to see every setting.

Does this look right? Shall I run it? (yes / no)
