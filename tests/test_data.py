import io

from sklearn.model_selection import GroupShuffleSplit

from train import train as train_module
from train.train import CAT, NUM, TARGET


class FakeS3:
    def __init__(self, body):
        self.body = body
        self.calls = []

    def get_object(self, Bucket, Key):
        self.calls.append((Bucket, Key))
        return {"Body": io.BytesIO(self.body)}


def test_read_data_reads_csv_from_mocked_s3(monkeypatch, sample_df):
    fake = FakeS3(sample_df.to_csv(index=False).encode())
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://s3.test")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "prepared/test.csv")
    monkeypatch.setattr(train_module.boto3, "client", lambda *args, **kwargs: fake)

    df = train_module.read_data()

    assert fake.calls == [("test-bucket", "prepared/test.csv")]
    assert df.shape == sample_df.shape
    assert set(NUM + CAT + [TARGET, "listing_id"]) <= set(df.columns)
    assert df["bathrooms"].isna().sum() == 2


def test_group_split_keeps_listing_in_one_part(sample_df):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(sample_df, groups=sample_df["listing_id"]))

    train_ids = set(sample_df.iloc[train_idx]["listing_id"])
    test_ids = set(sample_df.iloc[test_idx]["listing_id"])

    assert train_ids.isdisjoint(test_ids)
    assert len(train_idx) + len(test_idx) == len(sample_df)
