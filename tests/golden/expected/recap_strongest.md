**On AAA, BBB, CCC, DDD. Each name's score is the 63-day change of the price. A name whose score cannot be computed at a decision gets no position. Buy the 3 highest scores.**

|  | Choice | Decided by |
|---|---|---|
| Signal | score: `change(close, 63)` | you |
| Positions | with 100 % of the money, buys the 3 highest scores, in equal parts | you (share of the money: default) |
| Instruments | AAA, BBB, CCC, DDD | you |
| Period | 2014-04-03 to 2017-12-29 (3.7 years) | default |
| Trades | every Tuesday, decided at the close (16:00 New York on a regular day), done at the next session's close | you (time: default) |
| Costs and cash | 0.05 % of each trade; cash earns nothing | default |
| The question | does it make money, more than cash? | default |
| Compared with | cash; or, when the rule holds more than 20 % of the money on average, the same instruments held all the time at that average; a gain under 1 % a year counts as nothing useful; shown beside: holding all the instruments in equal shares | default |
| Economic reason | none given | – |
| You will see | return a year, volatility | default |
| Try | 1st of this idea | – |

| Prices needed | Found | From | Period |
|---|---|---|---|
| AAA | yes | your file | 2014-01-02 to 2017-12-29 |
| BBB | yes | your file | 2014-01-02 to 2017-12-29 |
| CCC | yes | your file | 2014-01-02 to 2017-12-29 |
| DDD | yes | your file | 2014-01-02 to 2017-12-29 |

Shuffle test (the same positions moved in time, to see whether luck does as well): not run; it needs about 8 years here, so lucky timing cannot be ruled out.

Time to run: about 1 minute, and longer for several instruments.

To be told apart from luck, over 3.7 years and 1 try: a Sharpe ratio of about 0.87 (gain a year divided by its volatility).

- The file does not say when each price became known: each counts from that day's close.
- Dividends are not in the file: returns leave them out unless the prices are already adjusted.
- Splits are not in the file: a split reads as a fall unless the prices are already adjusted.
- The test starts on 2014-04-03, the first day the signal can be computed: prices start on 2014-01-02 and it needs 64 of them. It ends on 2017-12-29, the last day of prices.
- The ledger of tries is empty: if tries were made elsewhere, or in a session whose files are gone, they are not counted.

Ask for the details to see every setting.

Does this look right? Shall I run it? (yes / no)
