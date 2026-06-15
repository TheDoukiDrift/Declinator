RUSSIAN_LETTERS = 'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ'
END_TOKEN = 'END'
MAX_OUTPUT_LEN = 25


def word_to_features(word: str, gender: str, name_type: int,
                     pos: int, max_len: int = MAX_OUTPUT_LEN) -> dict:
    f = {
        'b': '1',
        'p': str(pos),
        'e': '1' if pos >= len(word) else '0',
        'g': gender,
        't': str(name_type),
        'l': str(min(len(word), 15)),
    }

    f['m2'] = word[pos - 2] if pos >= 2 and pos - 2 < len(word) else '^'
    f['m1'] = word[pos - 1] if pos >= 1 and pos - 1 < len(word) else '^'
    f['c0'] = word[pos] if pos < len(word) else '$'
    f['p1'] = word[pos + 1] if pos + 1 < len(word) else '$'
    f['p2'] = word[pos + 2] if pos + 2 < len(word) else '$'

    if pos >= len(word) - 4:
        for n in [1, 2, 3, 4]:
            if len(word) >= n:
                f[f's{n}'] = word[-n:]

    return f


def word_to_labels(word: str, max_len: int = MAX_OUTPUT_LEN) -> list:
    return [word[i] if i < len(word) else END_TOKEN for i in range(max_len)]


def make_sequence(word: str, output: str, gender: str, name_type: int,
                  max_len: int = MAX_OUTPUT_LEN):
    X = [word_to_features(word, gender, name_type, i, max_len)
         for i in range(max_len)]
    y = word_to_labels(output, max_len)
    return X, y
