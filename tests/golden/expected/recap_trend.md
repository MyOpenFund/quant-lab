**On AAA. Buy when the 10-day average of the price is above the 40-day average of the price. Sell short when the 10-day average of the price is below the 40-day average of the price. Hold a position only while its condition is true at the decision. A day when neither side is true and one cannot be computed gives no position.**

|  | Choice | Decided by |
|---|---|---|
| Signal | long_when: `average(close, 10) > average(close, 40)`; short_when: `average(close, 10) < average(close, 40)` | you (holding: default) |
| Positions | 100 % of the money, bought or sold short, else cash | you (share of the money: default) |
| Instruments | AAA | you |
| Period | 2014-02-28 to 2017-12-29 (3.8 years) | default |
| Trades | every session, decided at the close (16:00 New York on a regular day), done at the next session's close | you (time: default) |
| Costs and cash | 0.05 % of each trade; selling short costs 0.25 % a year; cash earns nothing | default |
| The question | does it make money, more than cash? | default |
| Compared with | cash; or, when what the rule buys less what it sells short is more than 20 % of the money on average, the same instrument held all the time at that average; a gain under 1 % a year counts as nothing useful; shown beside: holding the same instrument all the time | default |
| Economic reason | none given | – |
| You will see | return a year, volatility | default |
| Try | 1st of this idea | – |

Prices: your file, 2014-01-02 to 2017-12-29.

Shuffle test (the same positions moved in time, to see whether luck does as well): not run; it needs about 5 years here, so lucky timing cannot be ruled out.

Time to run: about 1 minute.

To be told apart from luck, over 3.8 years and 1 try: a Sharpe ratio of about 0.86 (gain a year divided by its volatility).

- The file does not say when each price became known: each counts from that day's close.
- Dividends are not in the file: returns leave them out unless the prices are already adjusted.
- Splits are not in the file: a split reads as a fall unless the prices are already adjusted.
- The test starts on 2014-02-28, the first day the signal can be computed: prices start on 2014-01-02 and it needs 40 of them. It ends on 2017-12-29, the last day of prices.
- The ledger of tries is empty: if tries were made elsewhere, or in a session whose files are gone, they are not counted.

Ask for the details to see every setting.

Does this look right? Shall I run it? (yes / no)
