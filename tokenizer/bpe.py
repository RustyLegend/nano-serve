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

        num_merges = 256 - vocab_size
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


#Testing
def main():
    tokenizer = BPETokenizer()
    text = "Ｕｎｉｃｏｄｅ! 🅤🅝🅘🅒🅞🅓🅔‽ 🇺‌🇳‌🇮‌🇨‌🇴‌🇩‌🇪! 😄 The very name strikes fear and awe into the hearts of programmers worldwide. We all know we ought to “support Unicode” in our software (whatever that means—like using wchar_t for all the strings, right?). But Unicode can be abstruse, and diving into the thousand-page Unicode Standard plus its dozens of supplementary annexes, reports, and notes can be more than a little intimidating. I don’t blame programmers for still finding the whole thing mysterious, even 30 years after Unicode’s inception."
    tokenizer.train(text, 276)
    ids = list(map(int, text.encode('utf-8')))
    print( tokenizer.decode(ids) == text)

if __name__ == '__main__':
    main()