import regex as re
from .bpe import BPETokenizer

class RegexTokenizer(BPETokenizer):

    def __init__(self):
        super().__init__()
        self.pattern = re.compile(
            r"'s|'t|'re|'ve|'m|'ll|'d"
            r"| ?\p{L}+"
            r"| ?\p{N}+"
            r"| ?[^\s\p{L}\p{N}]+"
            r"|\s+(?!\S)"
            r"|\s+"
        )

    def get_stats(self, ids):
        count_map = {}

        for sub_id in ids:
            for pair in zip(sub_id, sub_id[1:]):
                count_map[pair] = count_map.get(pair, 0) + 1

        return count_map

    def train(self, text, vocab_size):
        if vocab_size < 256:
            raise ValueError("Vocabulary size cannot be below 256")

        self.vocab = {idx : bytes(idx) for idx in range(256)}
        self.merges = {}

        chunks = self.pattern.findall(text)
        ids = [list(chunk.encode('utf-8')) for chunk in chunks]
        num_merges = vocab_size - 256

        for i in range(num_merges):
            count_map = self.get_stats(ids)

            if not count_map:
                break

            max_pair = max(count_map, key = count_map.get)
            p0, p1 = max_pair
            new_id = i + 256
            ids = [self.merge(sub_id, max_pair, new_id) for sub_id in ids]
            self.merges[max_pair] = new_id
            self.vocab[new_id] = self.vocab[p0] + self.vocab[p1]

    def encode(self, text):
        chunks = self.pattern.findall(text)
        ids = [list(chunk.encode('utf-8')) for chunk in chunks]

        while True:
            stats = self.get_stats(ids)

            if not stats:
                break

            pair = min(stats, key = lambda p : self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break
            id = self.merges[pair]
            ids = [self.merge(sub_id, pair, id) for sub_id in ids]

        return [idx for sub_id in ids for idx in sub_id]