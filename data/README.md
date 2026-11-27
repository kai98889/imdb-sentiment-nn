# Course data

The workflow downloads [imdb_top_500.csv](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/master/session-400/datasets/imdb_top_500.csv) directly from the course repository and checks its SHA-256 before use. It contains 250 positive and 250 negative reviews with a text field, binary label, and rating. The classifier uses the text only. The rating is excluded from all features.
