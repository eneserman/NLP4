# Raw data sources

The files in this folder are stored exactly as published (`SHA256SUMS` lists their
hashes). `python -m src.download` fetches them again.

| Folder | Source | Content used | License |
|---|---|---|---|
| `nllb_mined/` | [allenai/nllb](https://huggingface.co/datasets/allenai/nllb), config `prs_Arab-pbt_Arab`, file `https://storage.googleapis.com/allennlp-data-bucket/nllb/prs_Arab-pbt_Arab.gz` | 116,147 web-mined Dari-Pashto pairs with LASER3 score, language-ID scores and source URLs | ODC-BY 1.0; the original web sources keep their own terms |
| `tico19/` | [TICO-19](https://tico-19.github.io/), `tico19-testset.zip`, English-Dari and English-Pashto files | 971 dev and 2,100 test segments, health domain, human translation from English | CC0 1.0 |
| `flores200/` | [FLORES-200](https://github.com/facebookresearch/flores), `flores200_dataset.tar.gz`, English, Dari and Pashto files | 997 dev and 1,012 devtest sentences, human translation from English | CC BY-SA 4.0 |

Columns of the mined TSV: Dari, Pashto, LASER score, Dari LID score, Pashto LID score,
Dari source, Dari URL, Pashto source, Pashto URL.

The cleaned corpus in `../clean` and the splits are derived from `nllb_mined` and are
shared under ODC-BY 1.0 with attribution to Meta AI and the Allen Institute for AI.

Some mined rows carry the source name `NLLB-Seed` (a translated seed set published
under CC BY-SA 4.0); the file is redistributed unchanged, including those rows.
