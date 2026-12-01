# External word norms

The pipeline uses one external resource: the NRC Valence, Arousal and Dominance Lexicon v1 (Mohammad 2018), human ratings of single words. It is the same lexicon the organisers used for the provided `nrc_` columns; we read it directly so that the rules of `pipeline/lexicon.py` can see word order in the original language.

| File in `nrc_vad/` | File in the original archive |
| --- | --- |
| `en.txt` | `NRC-VAD-Lexicon/NRC-VAD-Lexicon.txt` |
| `fr.txt` | `NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt` |
| `README.txt` | The lexicon's own README, with its terms of use |

The lexicon is the property of the National Research Council Canada and is free for non-commercial research and educational use. The two files are included here only so that the code can be run for the Hi!ckathon assessment. To use the lexicon yourself, get it from its home page:

https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon.zip

Saif M. Mohammad. 2018. Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English Words. Proceedings of ACL 2018.
