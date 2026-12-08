# Upstream dataset attribution

Brown, M. (2013). **Dow Jones Index [Dataset]**. UCI Machine Learning Repository.
https://doi.org/10.24432/C5788V

Dataset page: https://archive.ics.uci.edu/dataset/312/dow%2Bjones%2Bindex

Archive: https://archive.ics.uci.edu/static/public/312/dow%2Bjones%2Bindex.zip

`dow_jones_index.data` is an unmodified copy of the data member of that archive,
retrieved on 2026-12-08. SHA256:
`24b8f83168153d9cd0bc6121d3979bd8c70fb7b58a94b920194135cbe003090b`.

UCI identifies the dataset's license as **Creative Commons Attribution 4.0
International**, https://creativecommons.org/licenses/by/4.0/ . Credit belongs
to the original dataset author. Our generated repair episodes are adaptations:
they combine the historical weekly closes with simulated accounts, orders and
disruptions as documented in `../README.md`.

The upstream CSV contains future-week columns. The generator reads only
`stock`, `date` and `close`; future columns are not used or exported into model
inputs. The unmodified source is included so the generated data can be audited
and reproduced without downloading a potentially different revision.
