class BPETokenizer:

    def __init__(self):
        self.vocab = {idx : bytes([idx]) for idx in range(256)}
        self.merges = {}

    def get_stats(self, ids):
        count_map = {}
        for pair in zip(ids, ids[1:]):
            count_map[pair] = count_map.get(pair, 0) + 1
        return count_map

    def merge(self, ids, pair, new_id):
        i = 0
        new_ids = []

        while(i < len(ids)):

            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
                new_ids.append(new_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1

        return new_ids

    def train(self, text, vocab_size):
        num_merges = vocab_size - 256
        ids = list(map(int, text.encode('utf-8')))

        for i in range(num_merges):
            count_map = self.get_stats(ids)
            max_pair = max(count_map, key=count_map.get)
            new_id = i + 256
            ids = self.merge(ids, max_pair, new_id)
            self.merges[max_pair] = new_id
            p0, p1 = max_pair
            self.vocab[new_id] = self.vocab[p0] + self.vocab[p1]

    def decode(self, ids):
        tokens = b"".join(self.vocab[idx] for idx in ids)
        text = tokens.decode('utf-8', errors='replace')
        return text

    def encode(self, text):
        ids = list(map(int, text.encode('utf-8')))

        while True:
            stats = self.get_stats(ids)

            if not stats:
                break

            pair = min(stats, key = lambda p : self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break
            id = self.merges[pair]
            ids = self.merge(ids, pair, id)

        return ids