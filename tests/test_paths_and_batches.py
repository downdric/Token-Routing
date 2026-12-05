import os
import tempfile
import unittest
from token_routing.mask_config import DEFAULT_MASK_CONFIG, get_mask_config
from token_routing.train.train_datasets import UnifyDatasetSingleDatasetForBatch


class SourceDataset:
    def __init__(self, tag):
        self.tag = tag

    def __len__(self):
        return 31

    def __getitem__(self, index):
        return self.tag


class ConfigurationTests(unittest.TestCase):
    def test_default_configuration_works_outside_repository(self):
        previous = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as directory:
                os.chdir(directory)
                config = get_mask_config()
                self.assertEqual(config.MODEL.SWIN.EMBED_DIM, 128)
                self.assertEqual(config.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES, 100)
                self.assertTrue(os.path.isabs(DEFAULT_MASK_CONFIG))
        finally:
            os.chdir(previous)

    def test_arbitrary_microbatch_sizes_remain_homogeneous(self):
        for size in (1, 3, 4, 5, 17):
            dataset = UnifyDatasetSingleDatasetForBatch(
                [SourceDataset("a"), SourceDataset("b")], [1, 1], size
            )
            batches = [[dataset[i * size + j] for j in range(size)] for i in range(4)]
            self.assertEqual(
                [set(batch) for batch in batches], [{"a"}, {"b"}, {"a"}, {"b"}]
            )


if __name__ == "__main__":
    unittest.main()
