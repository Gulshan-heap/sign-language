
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
