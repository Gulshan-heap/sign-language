
### E1 – Latency per stage (ms) – excludes the VAD end-of-speech wait

ASR time is the time for one cloud call on the whole utterance (not streaming). Requests that hit a rate limit and were retried are excluded (last column); NaN = every request in that group was retried.

|                               |   n |   ASR p50 |   MT p50 |   TTS p50 |   E2E p50 |   E2E p95 |   excluded (retried) |
|:------------------------------|----:|----------:|---------:|----------:|----------:|----------:|---------------------:|
| ('groq+sarvam+auto', 'bn→en') | 2.0 |     908.9 |    841.5 |    2189.1 |    3939.4 |    3942.9 |                  6.0 |
| ('groq+sarvam+auto', 'en→bn') | 8.0 |    2314.6 |    866.0 |    3131.6 |    6353.0 |    8926.9 |                  0.0 |
| ('groq+sarvam+auto', 'en→hi') | 8.0 |    2314.6 |    904.2 |    2077.9 |    5907.3 |    9138.2 |                  0.0 |
| ('groq+sarvam+auto', 'en→mr') | 8.0 |    2314.6 |   1165.7 |    3618.6 |    7930.6 |   10030.7 |                  0.0 |
| ('groq+sarvam+auto', 'en→pa') | 8.0 |    2314.6 |   1093.1 |    2235.6 |    6983.4 |   10425.0 |                  0.0 |
| ('groq+sarvam+auto', 'en→ta') | 8.0 |    2314.6 |    943.0 |    3190.2 |    7529.3 |    9434.4 |                  0.0 |
| ('groq+sarvam+auto', 'en→te') | 8.0 |    2314.6 |   1012.5 |    3423.4 |    7271.8 |    9222.8 |                  0.0 |
| ('groq+sarvam+auto', 'hi→en') | 7.0 |     375.2 |    702.9 |    2091.5 |    3078.4 |    4481.4 |                  1.0 |
| ('groq+sarvam+auto', 'mr→en') | 0.0 |     nan   |    nan   |     nan   |     nan   |     nan   |                  8.0 |
| ('groq+sarvam+auto', 'pa→en') | 1.0 |     439.6 |   1298.0 |    1585.0 |    3322.6 |    3322.6 |                  7.0 |
| ('groq+sarvam+auto', 'ta→en') | 0.0 |     nan   |    nan   |     nan   |     nan   |     nan   |                  8.0 |
| ('groq+sarvam+auto', 'te→en') | 0.0 |     nan   |    nan   |     nan   |     nan   |     nan   |                  8.0 |
| ('sarvam-extended', 'en→gu')  | 3.0 |    1820.5 |    879.2 |    4041.5 |    6699.2 |    7530.4 |                  0.0 |
| ('sarvam-extended', 'en→kn')  | 3.0 |    1820.5 |   1365.5 |    3510.3 |    7068.3 |    7883.4 |                  0.0 |
| ('sarvam-extended', 'en→ml')  | 3.0 |    1820.5 |   1479.5 |    4742.7 |    7548.2 |    9184.6 |                  0.0 |
| ('sarvam-extended', 'en→ur')  | 3.0 |    1820.5 |   1692.2 |    3040.9 |    7074.7 |    7378.4 |                  0.0 |
| ('sarvam-extended', 'gu→en')  | 3.0 |    1996.5 |    852.7 |    2825.4 |    5567.7 |    6552.2 |                  0.0 |
| ('sarvam-extended', 'kn→en')  | 3.0 |    1857.0 |    692.3 |    1935.3 |    4504.0 |    5257.0 |                  0.0 |
| ('sarvam-extended', 'ml→en')  | 3.0 |    2937.5 |    652.0 |    2132.0 |    6490.9 |    6592.0 |                  0.0 |
| ('sarvam-extended', 'ur→en')  | 3.0 |    1510.0 |    907.9 |    3129.5 |    4916.9 |    6397.2 |                  0.0 |


### E2 – ASR accuracy on FLEURS (lower is better)

|                            |   clips |   WER % |   CER % |
|:---------------------------|--------:|--------:|--------:|
| ('groq+sarvam+auto', 'bn') |     8.0 |    84.0 |    30.2 |
| ('groq+sarvam+auto', 'en') |     8.0 |     4.5 |     2.5 |
| ('groq+sarvam+auto', 'hi') |     8.0 |    28.4 |     8.5 |
| ('groq+sarvam+auto', 'mr') |     8.0 |    82.6 |    32.7 |
| ('groq+sarvam+auto', 'pa') |     8.0 |    91.8 |    44.1 |
| ('groq+sarvam+auto', 'ta') |     8.0 |    64.2 |    17.0 |
| ('groq+sarvam+auto', 'te') |     8.0 |    68.3 |    25.6 |
| ('sarvam-extended', 'en')  |     3.0 |     3.3 |     1.2 |
| ('sarvam-extended', 'gu')  |     3.0 |     5.5 |     2.2 |
| ('sarvam-extended', 'kn')  |     3.0 |     6.2 |     1.2 |
| ('sarvam-extended', 'ml')  |     3.0 |    11.9 |     0.9 |
| ('sarvam-extended', 'ur')  |     3.0 |    17.0 |     5.2 |


### E5 – End-to-end quality: speech → translated text vs human reference (chrF, higher is better)

|                               |   n |   chrF |
|:------------------------------|----:|-------:|
| ('groq+sarvam+auto', 'bn→en') | 8.0 |   27.3 |
| ('groq+sarvam+auto', 'en→bn') | 8.0 |   45.9 |
| ('groq+sarvam+auto', 'en→hi') | 7.0 |   50.6 |
| ('groq+sarvam+auto', 'en→mr') | 8.0 |   46.2 |
| ('groq+sarvam+auto', 'en→pa') | 5.0 |   56.0 |
| ('groq+sarvam+auto', 'en→ta') | 8.0 |   49.0 |
| ('groq+sarvam+auto', 'en→te') | 7.0 |   42.7 |
| ('groq+sarvam+auto', 'hi→en') | 8.0 |   47.6 |
| ('groq+sarvam+auto', 'mr→en') | 8.0 |   35.9 |
| ('groq+sarvam+auto', 'pa→en') | 8.0 |   27.1 |
| ('groq+sarvam+auto', 'ta→en') | 8.0 |   30.4 |
| ('groq+sarvam+auto', 'te→en') | 8.0 |   37.8 |
| ('sarvam-extended', 'en→gu')  | 3.0 |   57.7 |
| ('sarvam-extended', 'en→kn')  | 3.0 |   47.4 |
| ('sarvam-extended', 'en→ml')  | 3.0 |   41.2 |
| ('sarvam-extended', 'gu→en')  | 3.0 |   75.5 |
| ('sarvam-extended', 'kn→en')  | 3.0 |   56.7 |
| ('sarvam-extended', 'ml→en')  | 3.0 |   58.0 |
| ('sarvam-extended', 'ur→en')  | 3.0 |   34.9 |


### E3 – Machine translation quality & latency (FLORES sentences)

BLEU = spBLEU (FLORES-200 tokenizer); chrF++ is the more reliable metric for Indic languages.

|                     |    n |   BLEU |   chrF++ |   p50 ms |   p95 ms |
|:--------------------|-----:|-------:|---------:|---------:|---------:|
| ('sarvam', 'bn→en') | 10.0 |   30.9 |     52.1 |    779.8 |   1013.7 |
| ('sarvam', 'en→bn') | 10.0 |   32.7 |     44.6 |    750.8 |   1019.9 |
| ('sarvam', 'en→hi') | 10.0 |   51.1 |     67.5 |    871.1 |   1732.2 |
| ('sarvam', 'en→mr') | 10.0 |   34.7 |     52.0 |    872.8 |   1198.1 |
| ('sarvam', 'en→pa') | 10.0 |   45.5 |     58.6 |    875.3 |   1195.2 |
| ('sarvam', 'en→ta') | 10.0 |   34.6 |     54.5 |    719.5 |    986.0 |
| ('sarvam', 'en→te') | 10.0 |   47.9 |     60.8 |    827.2 |   1158.2 |
| ('sarvam', 'hi→en') | 10.0 |   38.8 |     59.8 |    768.0 |   1095.4 |
| ('sarvam', 'mr→en') | 10.0 |   33.9 |     55.1 |    689.2 |    952.3 |
| ('sarvam', 'pa→en') | 10.0 |   35.6 |     57.4 |    766.0 |    946.6 |
| ('sarvam', 'ta→en') | 10.0 |   32.8 |     52.9 |    745.4 |   1129.5 |
| ('sarvam', 'te→en') | 10.0 |   26.6 |     48.6 |    739.2 |   1030.3 |


### E4 – TTS intelligibility (TTS → ASR round trip) and latency

|                |   n |   round-trip WER % |   CER % |   TTS p50 ms |   first-byte p50 ms |   audio s/char |
|:---------------|----:|-------------------:|--------:|-------------:|--------------------:|---------------:|
| ('auto', 'bn') | 5.0 |                6.0 |     1.5 |       2657.0 |              1930.5 |            0.1 |
| ('auto', 'en') | 5.0 |                8.9 |     5.3 |       2410.9 |              1514.4 |            0.1 |
| ('auto', 'hi') | 5.0 |                6.1 |     1.5 |       1983.0 |              1465.1 |            0.1 |
| ('auto', 'mr') | 5.0 |               13.4 |     3.1 |       2917.9 |              2058.9 |            0.1 |
| ('auto', 'pa') | 5.0 |               11.1 |     3.6 |       2709.3 |              2709.2 |            0.1 |
| ('auto', 'ta') | 5.0 |                7.0 |     2.4 |       4801.9 |              3020.5 |            0.1 |
| ('auto', 'te') | 5.0 |                6.2 |     0.1 |       3404.7 |              1976.8 |            0.1 |


### E2b – ASR provider comparison on the same clean FLEURS clips

This comparison decides the ASR routing (config.ASR_ROUTE).

|                  |   clips |   WER % |   CER % |   ASR p50 ms (no retries) |
|:-----------------|--------:|--------:|--------:|--------------------------:|
| ('bn', 'groq')   |     8.0 |    84.0 |    30.2 |                     908.9 |
| ('bn', 'sarvam') |     8.0 |    10.8 |     2.1 |                     339.4 |
| ('en', 'groq')   |     8.0 |     4.5 |     2.5 |                    2314.6 |
| ('en', 'sarvam') |     8.0 |     5.2 |     2.2 |                     360.5 |
| ('hi', 'groq')   |     8.0 |    28.4 |     8.5 |                     375.2 |
| ('hi', 'sarvam') |     8.0 |     4.5 |     1.6 |                     361.4 |
| ('mr', 'groq')   |     8.0 |    82.6 |    32.7 |                     nan   |
| ('mr', 'sarvam') |     8.0 |    17.1 |     6.1 |                     380.9 |
| ('pa', 'groq')   |     8.0 |    91.8 |    44.1 |                     439.6 |
| ('pa', 'sarvam') |     8.0 |    11.6 |     1.5 |                     378.6 |
| ('ta', 'groq')   |     8.0 |    64.2 |    17.0 |                     nan   |
| ('ta', 'sarvam') |     8.0 |    15.6 |     3.0 |                     381.1 |
| ('te', 'groq')   |     8.0 |    68.3 |    25.6 |                     nan   |
| ('te', 'sarvam') |     8.0 |    10.3 |     1.8 |                     379.6 |


### E6 – ASR word error rate (%) under white noise (SNR in dB) and a 300-3400 Hz telephone band

|                  |   clean |   snr20 |   snr10 |   snr5 |   snr0 |   phone |
|:-----------------|--------:|--------:|--------:|-------:|-------:|--------:|
| ('sarvam', 'en') |     5.2 |     3.9 |     4.9 |    7.4 |   32.7 |     3.9 |
| ('sarvam', 'hi') |     4.5 |     4.6 |     6.3 |    7.3 |   10.5 |     4.1 |


### E7 – % of single sentences wrongly cut into several utterances, by VAD end-of-speech silence

Each setting also adds that many ms of waiting before the pipeline can start.

|   min_silence_ms |    bn |   en |   hi |   mr |   pa |   ta |   te |
|-----------------:|------:|-----:|-----:|-----:|-----:|-----:|-----:|
|              200 | 100.0 | 50.0 | 55.0 | 95.0 | 85.0 | 60.0 | 65.0 |
|              300 | 100.0 | 40.0 | 55.0 | 65.0 | 60.0 | 50.0 | 50.0 |
|              400 |  70.0 | 30.0 | 50.0 | 50.0 | 40.0 | 30.0 | 30.0 |
|              600 |  30.0 | 10.0 | 10.0 | 30.0 | 10.0 | 15.0 | 10.0 |
|              800 |  20.0 |  5.0 |  0.0 |  0.0 |  0.0 | 10.0 |  5.0 |
|             1000 |  10.0 |  0.0 |  0.0 |  0.0 |  0.0 |  0.0 |  0.0 |
|             1500 |   5.0 |  0.0 |  0.0 |  0.0 |  0.0 |  0.0 |  0.0 |


### E9 – Concurrent sessions

|   sessions |   requests |   success % |   p50 ms |   p95 ms |   retries |
|-----------:|-----------:|------------:|---------:|---------:|----------:|
|          1 |        2.0 |       100.0 |   3534.2 |   3750.7 |       0.0 |
|          3 |        6.0 |       100.0 |   3878.6 |   4446.2 |       0.0 |
|          5 |       10.0 |       100.0 |   5832.9 |  10182.3 |       0.0 |
