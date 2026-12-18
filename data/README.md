# Data

This repository contains no participant data.

The experiments use the public DREAM dataset (Billing et al., "The DREAM Dataset: Supporting a data-driven
study of autism spectrum disorder and robot enhanced therapy", PLOS ONE 15(8): e0236939, 2020).
It can be obtained from the Swedish National Data Service:

- Catalogue entry: https://researchdata.se/en/catalogue/dataset/snd1156-1
- DOI: https://doi.org/10.5878/17p8-6k13

Access is subject to the conditions of the data provider. After download, the folder should look like this:

```
DREAMdataset/
├── User 3/
│   ├── User 3_..._Intervention 1_....json
│   └── ...
├── User 4/
└── ...
```

Point `data_root` in `configs/paths.yaml` (or the environment variable `ABAFORMER_DATA_ROOT`) to this folder.
In our copy, 2,796 labelled sessions of 56 children were usable (1,933 TT, 450 IM, 413 JA).

The exact train, validation and test assignments used in the paper are stored in `results/splits/`
(session ids refer to the order produced by `scripts/build_cache.py`, which sorts files by path).

To try the code without the real data, `scripts/make_demo_data.py` writes a small synthetic dataset in the
same format.
