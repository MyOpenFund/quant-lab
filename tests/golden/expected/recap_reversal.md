**On AAA. Buy when the price is below its 20-day average minus 2 times its 20-day standard deviation. Sell short when the price is above its 20-day average plus 2 times its 20-day standard deviation. Keep the position until the opposite signal, 126 sessions at most after the last signal.**

|  | Choice | Decided by |
|---|---|---|
| Signal | long_when: `close < average(close, 20) - 2 * stdev(close, 20)`; short_when: `close > average(close, 20) + 2 * stdev(close, 20)` | you (20 days and 126 sessions: default) |
| Positions | 100 % of the money, bought or sold short, else cash | you (share of the money: default) |
| Instruments | AAA | you |
| Period | 2014-01-30 to 2017-12-29 (3.9 years) | default |
| Trades | every session, decided at the close (16:00 New York on a regular day), done at the next session's close | you (time: default) |
| Costs and cash | 0.05 % of each trade; selling short costs 0.25 % a year; cash earns nothing | default |
| The question | does it make money, more than cash? | default |
| Compared with | cash; or, when what the rule buys less what it sells short is more than 20 % of the money on average, the same instrument held all the time at that average; a gain under 1 % a year counts as nothing useful; shown beside: holding the same instrument all the time | default |
| Economic reason | none given | – |
| You will see | return a year, volatility | default |
| Try | 1st of this idea | – |

Prices: your file, 2014-01-02 to 2017-12-29.

Shuffle test (the same positions moved in time, to see whether luck does as well): not run; it needs about 14 years here, so lucky timing cannot be ruled out.

Time to run: about 1 minute.

To be told apart from luck, over 3.9 years and 1 try: a Sharpe ratio of about 0.85 (gain a year divided by its volatility).

- The file does not say when each price became known: each counts from that day's close.
- Dividends are not in the file: returns leave them out unless the prices are already adjusted.
- Splits are not in the file: a split reads as a fall unless the prices are already adjusted.
- The test starts on 2014-01-30, the first day the signal can be computed: prices start on 2014-01-02 and it needs 20 of them. It ends on 2017-12-29, the last day of prices.
- The ledger of tries is empty: if tries were made elsewhere, or in a session whose files are gone, they are not counted.

Ask for the details to see every setting.

Does this look right? Shall I run it? (yes / no)
